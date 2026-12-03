"""P0-D1: deduplicated-candidate sensitivity for L1/L2."""
import json
import numpy as np
from collections import defaultdict

OUT = "logs/audit_dedup.txt"
src = open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
OUT = "logs/audit_dedup.txt"

frozen = fit_frozen()
rows = load_rows(CAND, SCORES)
byq = add_R(rows)
for r in rows:
    r["B5"] = float(frozen([r])[0]) if not r["missing"] else np.nan
    r["B1"] = r["generic"] / 100 if r["generic"] is not None else np.nan
qs = [q for q, g in byq.items() if not g[0]["overlap_pilot"]]


def ndcg(gains, k):
    d = sum((1.0 if x else 0.0) / np.log2(i + 2) for i, x in enumerate(gains[:k]))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(k, sum(gains))))
    return d / idcg if idcg else 0.0


def metrics(groups, score_key):
    idx = [i for q in groups for i in range(len(groups[q]))]
    # groups maps q -> list of rows
    allr = [r for q in groups for r in groups[q]]
    y = [r["is_gt"] for r in allr]
    pooled = auc([r[score_key] for r in allr], y)
    w = []
    p1 = p3 = n3 = 0.0
    nw = 0
    for q, g in groups.items():
        yq = [r["is_gt"] for r in g]
        k = sum(yq)
        if 1 <= k <= len(g) - 1:
            a = auc([r[score_key] for r in g], yq)
            if a is not None:
                w.append(a)
                nw += k * (len(g) - k)
        order = sorted(g, key=lambda r: -r[score_key])
        gains = [r["is_gt"] for r in order]
        p1 += float(gains[0]); p3 += sum(gains[:3]) / 3; n3 += ndcg(gains, 3)
    return pooled, float(np.mean(w)), p1 / len(groups), p3 / len(groups), n3 / len(groups), nw


orig = {q: [r for r in byq[q] if not r["missing"]] for q in qs}
dedup = {}
for q in qs:
    seen = {}
    for r in byq[q]:
        if not r["missing"]:
            seen.setdefault(r["candidate"], r)
    dedup[q] = list(seen.values())
# recompute R and B5 on dedup pools
for q, g in dedup.items():
    V = np.array([[x["E"] / 100, x["S"] / 100, x["A"] / 100] for x in g])
    for i, x in enumerate(g):
        m = np.delete(V, i, axis=0).mean(axis=0); v = V[i]
        x["R_d"] = (float(v @ m / ((np.linalg.norm(v) * np.linalg.norm(m)) + 1e-9)) + 1) / 2
    b5 = frozen(g)
    for x, b in zip(g, b5):
        x["B5_d"] = float(b)
        x["sim_d"] = x["sim"]

L = [f"primary questions={len(qs)}", ""]
for label, groups, sk in (("original", orig, "B5"), ("dedup", dedup, "B5_d")):
    p, w, p1, p3, n3, nw = metrics(groups, sk)
    L.append(f"{label}: pooledB0={metrics(groups,'sim')[0]:.4f} pooledB5={p:.4f} "
             f"withinB0={metrics(groups,'sim')[1]:.4f} withinB5={w:.4f} "
             f"P@1={p1:.4f} P@3={p3:.4f} nDCG={n3:.4f} Nw={nw}")
L.append("")
# paired B5-B0 differences on each pool
def diff_metrics(groups, b5key):
    pooled0 = metrics(groups, "sim")[0]; pooled5 = metrics(groups, b5key)[0]
    w0 = metrics(groups, "sim")[1]; w5 = metrics(groups, b5key)[1]
    return pooled5 - pooled0, w5 - w0
L.append(f"original dB pooled={diff_metrics(orig,'B5')[0]:+.4f} within={diff_metrics(orig,'B5')[1]:+.4f}")
L.append(f"dedup    dB pooled={diff_metrics(dedup,'B5_d')[0]:+.4f} within={diff_metrics(dedup,'B5_d')[1]:+.4f}")
changed = [q for q in qs if len(orig[q]) != len(dedup[q])]
L.append(f"questions changed by dedup: {len(changed)} {changed}")
txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
