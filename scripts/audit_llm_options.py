"""Matched-information B1+Options vs B5 comparison."""
import json
import numpy as np

OUT = "logs/audit_b1_options.txt"
src = open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
OUT = "logs/audit_b1_options.txt"
frozen = fit_frozen()
rows = load_rows(CAND, SCORES)
byq = add_R(rows)
for r in rows:
    r["B5"] = float(frozen([r])[0]) if not r["missing"] else np.nan
    r["B1"] = r["generic"] / 100 if r["generic"] is not None else np.nan

opt = {}
for line in open("logs/rcmr_l2_b1_options.jsonl"):
    d = json.loads(line)
    opt[(d["qid"], d["candidate"])] = (d["score"] / 100.0) if d["score"] is not None else np.nan
for r in rows:
    r["B1opt"] = opt.get((r["qid"], r["candidate"]), np.nan)
qs = [q for q, g in byq.items() if not g[0]["overlap_pilot"]]
missing = sum(1 for q in qs for r in byq[q] if not np.isfinite(r["B1opt"]))


def auc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool)
    p, n = s[y], s[~y]
    return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


def ndcg(gains, k):
    d = sum((1.0 if x else 0.0) / np.log2(i + 2) for i, x in enumerate(gains[:k]))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(k, sum(gains))))
    return d / idcg if idcg else 0.0


def met(key):
    allr = [r for q in qs for r in byq[q] if not r["missing"] and np.isfinite(r[key])]
    y = [r["is_gt"] for r in allr]
    pooled = auc([r[key] for r in allr], y)
    w, p1, p3, n3 = [], 0.0, 0.0, 0.0
    for q in qs:
        g = [r for r in byq[q] if not r["missing"] and np.isfinite(r[key])]
        if not g:
            continue
        yq = [r["is_gt"] for r in g]; k = sum(yq)
        if 1 <= k <= len(g) - 1:
            w.append(auc([r[key] for r in g], yq))
        order = sorted(g, key=lambda r: -r[key]); gains = [r["is_gt"] for r in order]
        p1 += float(gains[0]); p3 += sum(gains[:3]) / 3; n3 += ndcg(gains, 3)
    return pooled, float(np.mean(w)), p1 / len(qs), p3 / len(qs), n3 / len(qs)


L = [f"missing B1opt={missing}"]
for name, key in (("B0", "sim"), ("B1", "B1"), ("B1+Options", "B1opt"), ("B5", "B5")):
    p, w, p1, p3, n3 = met(key)
    L.append(f"{name}: pooled={p:.4f} within={w:.4f} P@1={p1:.4f} P@3={p3:.4f} nDCG={n3:.4f}")

# paired bootstrap for B5 - B1opt
rng = np.random.default_rng(2026)
for a, b in (("B5", "B1opt"), ("B1opt", "B1")):
    dp, dw = [], []
    for _ in range(2000):
        sel = [qs[i] for i in rng.integers(0, len(qs), len(qs))]
        allr = [r for q in sel for r in byq[q] if not r["missing"] and np.isfinite(r[a]) and np.isfinite(r[b])]
        y = [r["is_gt"] for r in allr]
        dp.append(auc([r[a] for r in allr], y) - auc([r[b] for r in allr], y))
        dq = []
        for q in sel:
            g = [r for r in byq[q] if not r["missing"] and np.isfinite(r[a]) and np.isfinite(r[b])]
            yq = [r["is_gt"] for r in g]
            if 1 <= sum(yq) <= len(g) - 1:
                dq.append(auc([r[a] for r in g], yq) - auc([r[b] for r in g], yq))
        dw.append(np.mean(dq))
    L.append(f"{a}-{b}: pooled={np.mean(dp):+.4f} [{np.percentile(dp,2.5):+.4f},{np.percentile(dp,97.5):+.4f}] "
             f"within={np.mean(dw):+.4f} [{np.percentile(dw,2.5):+.4f},{np.percentile(dw,97.5):+.4f}]")
txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
