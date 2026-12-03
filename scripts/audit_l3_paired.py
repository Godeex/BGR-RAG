"""Canonical paired analysis for L3 arms and reader interaction.

Bootstrap: 2,000 question-clustered resamples, seed 2026. McNemar: exact two-sided.
"""
import json
import numpy as np
from scipy.stats import binomtest

OUT = "logs/audit_l3_paired.txt"
core = {str(r["id"]): r for r in (json.loads(l) for l in open("logs/mrag_vlm_core.jsonl"))}
rnd = {str(r["id"]): r for r in (json.loads(l) for l in open("logs/mrag_vlm_random.jsonl"))}
r2 = {str(r["id"]): r for r in (json.loads(l) for l in open("logs/mrag_vlm_reader2.jsonl"))}
ids = [k for k in core if k in rnd and k in r2]
rng = np.random.default_rng(2026)


def arr(rows, arm):
    return np.array([int(bool(r[f"{arm}_ok"])) for r in rows], float)


q = [core[k] for k in ids]
i = [r2[k] for k in ids]
qr = [rnd[k] for k in ids]
qa = {"closed": arr(q, "closed"), "random": arr(qr, "random"),
      "provided": arr(q, "provided"), "gt": arr(q, "gt")}
ia = {a: arr(i, a) for a in ("closed", "random", "provided", "gt")}


def pair(x, y):
    d = x - y
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    up = int((d > 0).sum())
    down = int((d < 0).sum())
    p = binomtest(min(up, down), up + down, 0.5).pvalue if up + down else 1.0
    return d.mean(), lo, hi, up, down, p


L = [f"n={len(ids)}; bootstrap=2,000; seed=2026; McNemar exact two-sided"]
for name, a in (("Qwen3-VL-4B", qa), ("InternVL3-8B", ia)):
    L.append(f"\n== {name} ==")
    for arm in ("closed", "random", "provided", "gt"):
        L.append(f"  {arm}: {a[arm].mean():.4f}")
    for x, y in (("random", "closed"), ("provided", "random"), ("provided", "closed"),
                 ("gt", "closed")):
        d, lo, hi, up, down, p = pair(a[x], a[y])
        L.append(f"  {x}-{y}: {d:+.4f} [{lo:+.4f},{hi:+.4f}] up={up} down={down} p={p:.4g}")

for label, x, y in (("retrieval", "provided", "closed"), ("relevance", "provided", "random")):
    dq = qa[x] - qa[y]
    di = ia[x] - ia[y]
    d = dq - di
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    L.append(f"\ninteraction {label}: qwen={dq.mean():+.4f} internvl={di.mean():+.4f} "
             f"diff={d.mean():+.4f} [{lo:+.4f},{hi:+.4f}]")

txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
