"""Offline sensitivity of pooled/within-query AUROC to candidate-pool size.

Uses only cached per-candidate scores (no model calls). For each question the
five provided candidates are subsampled to m in {3,4,5}; every draw is scored
with the same frozen B0/B1/B5 functions. Reports composition (positive rate,
eligible questions, within/cross pair counts) and the distribution of
Delta pooled / Delta within-query AUROC across draws.

Output: logs/audit_pool_sensitivity.txt
"""
import json, math
import numpy as np
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

MAN = "data/MRAG-Bench/manifest.json"
CAND = "logs/rcmr_l2_candidates.jsonl"
SCORES = "logs/rcmr_l2_scores.jsonl"
EMB = "logs/mrag_dino_emb.npz"
P0C = "logs/rcmr_p0_candidates.jsonl"
P0S = "logs/rcmr_p0_scores.jsonl"
OUT = "logs/audit_pool_sensitivity.txt"

man = json.load(open(MAN))
by = {q["id"]: q for q in man["questions"]}
z = np.load(EMB, allow_pickle=True)
emb, order = z["emb"], list(z["order"])
idx = {h: i for i, h in enumerate(order)}


def load_rows(cand_path, score_path):
    C = [json.loads(l) for l in open(cand_path)]
    S = {(r["qid"], r["candidate"]): r for r in (json.loads(l) for l in open(score_path))}
    out = []
    for c in C:
        s = S.get((c["qid"], c["candidate"]))
        if not s:
            continue
        mis = s.get("missing")
        if mis is None:
            mis = not s.get("ok", False)
        r = {**c, **{k: s.get(k) for k in ("generic", "E", "S", "A")}, "missing": mis}
        r["sim"] = float(emb[idx[by[c["qid"]]["query"]]] @ emb[idx[c["candidate"]]]) if c["candidate"] in idx else np.nan
        out.append(r)
    return out


def add_R(rows):
    byq = defaultdict(list)
    for r in rows:
        byq[r["qid"]].append(r)
    for q, g in byq.items():
        V = np.array([[x["E"] / 100, x["S"] / 100, x["A"] / 100] for x in g])
        for i, x in enumerate(g):
            m = np.delete(V, i, axis=0).mean(axis=0)
            v = V[i]
            x["R"] = (float(v @ m / ((np.linalg.norm(v) * np.linalg.norm(m)) + 1e-9)) + 1) / 2
    return byq


def fit_frozen():
    rows = load_rows(P0C, P0S)
    add_R(rows)
    dev = [r for r in rows if r["split"] == "dev" and not r["missing"]]
    X = np.array([[r["E"], r["S"], r["A"], r["R"]] for r in dev], float)
    y = np.array([r["is_gt"] for r in dev], int)
    s = StandardScaler().fit(X)
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(s.transform(X), y)
    return lambda rr: clf.predict_proba(s.transform(np.array([[x["E"], x["S"], x["A"], x["R"]] for x in rr], float)))[:, 1]


frozen = fit_frozen()
rows = load_rows(CAND, SCORES)
byq = add_R(rows)
for r in rows:
    r["B5"] = float(frozen([r])[0]) if not r["missing"] else np.nan
    r["B1"] = r["generic"] / 100 if r["generic"] is not None else np.nan

qs = [q for q, g in byq.items() if not g[0]["overlap_pilot"]]


def auc(s, y):
    s = np.asarray(s, float)
    y = np.asarray(y, bool)
    p, n = s[y], s[~y]
    if len(p) == 0 or len(n) == 0:
        return None
    return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


rng = np.random.default_rng(11)
D = 200
L = ["Offline candidate-pool size sensitivity (398 primary questions, no model calls)",
     "Each draw subsamples m of the five cached candidates per question.", ""]
for m in (5, 4, 3):
    dp, dw, elig, posrate, nc, nw, d1p, d1w = [], [], [], [], [], [], [], []
    for _ in range(D if m < 5 else 1):
        pool = []
        for q in qs:
            g = [r for r in byq[q] if not r["missing"]]
            take = rng.choice(len(g), size=m, replace=False) if m < len(g) else np.arange(len(g))
            pool.extend(g[i] for i in take)
        y = [r["is_gt"] for r in pool]
        posrate.append(np.mean(y))
        # pair counts
        per_q = defaultdict(list)
        for r in pool:
            per_q[r["qid"]].append(r)
        nw.append(sum(sum(1 for a in g if a["is_gt"]) * sum(1 for a in g if not a["is_gt"])
                      for g in per_q.values()))
        npos = sum(1 for r in pool if r["is_gt"])
        nneg = len(pool) - npos
        nc.append(npos * nneg - nw[-1])
        a0 = auc([r["sim"] for r in pool], y)
        a5 = auc([r["B5"] for r in pool], y)
        a1 = auc([r["B1"] for r in pool], y)
        dp.append(a5 - a0)
        d1p.append(a5 - a1)
        e = 0
        dq5, dq1 = [], []
        for q, g in per_q.items():
            yq = [r["is_gt"] for r in g]
            if 1 <= sum(yq) <= len(g) - 1:
                x0 = auc([r["sim"] for r in g], yq)
                x5 = auc([r["B5"] for r in g], yq)
                x1 = auc([r["B1"] for r in g], yq)
                if x0 is not None and x5 is not None:
                    e += 1
                    dq5.append(x5 - x0)
                    if x1 is not None:
                        dq1.append(x5 - x1)
        elig.append(e)
        dw.append(np.mean(dq5) if dq5 else np.nan)
        d1w.append(np.mean(dq1) if dq1 else np.nan)
    dp, dw, d1p, d1w = map(np.array, (dp, dw, d1p, d1w))
    L.append(f"m={m}: draws={len(dp)} pos_rate={np.mean(posrate):.3f} "
             f"eligible={np.mean(elig):.0f} N_within={np.mean(nw):.0f} N_cross={np.mean(nc):.0f}")
    L.append(f"  dPooled B5-B0 mean={np.mean(dp):+.4f} [{np.percentile(dp,2.5):+.4f},{np.percentile(dp,97.5):+.4f}]"
             f" P(>0)={np.mean(dp>0):.2f}")
    L.append(f"  dWithin B5-B0 mean={np.mean(dw):+.4f} [{np.percentile(dw,2.5):+.4f},{np.percentile(dw,97.5):+.4f}]"
             f" P(<0)={np.mean(dw<0):.2f}")
    L.append(f"  dPooled B5-B1 mean={np.mean(d1p):+.4f} [{np.percentile(d1p,2.5):+.4f},{np.percentile(d1p,97.5):+.4f}]"
             f" P(>0)={np.mean(d1p>0):.2f}")
    L.append(f"  dWithin B5-B1 mean={np.mean(d1w):+.4f} [{np.percentile(d1w,2.5):+.4f},{np.percentile(d1w,97.5):+.4f}]"
             f" P(<0)={np.mean(d1w<0):.2f}")

txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
