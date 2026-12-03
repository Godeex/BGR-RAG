"""Recompute Table 5 (per-query score normalization) from frozen scores."""
import json, numpy as np
from scipy.stats import rankdata

OUT = "logs/audit_normalization.txt"
src = open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
OUT = "logs/audit_normalization.txt"

frozen = fit_frozen()
rows = load_rows(CAND, SCORES)
byq = add_R(rows)
for r in rows:
    r["B5"] = float(frozen([r])[0]) if not r["missing"] else np.nan
    r["B1"] = r["generic"] / 100 if r["generic"] is not None else np.nan

qs = [q for q, g in byq.items() if not g[0]["overlap_pilot"]]


def auc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool)
    p, n = s[y], s[~y]
    if len(p) == 0 or len(n) == 0:
        return None
    return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


def transform(score, kind):
    x = np.asarray(score, float)
    if kind == "raw":
        return x
    if kind == "z":
        sd = x.std()
        return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)
    if kind == "minmax":
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
    if kind == "rank":
        return (rankdata(x, method="average") - 0.5) / len(x)
    raise ValueError(kind)


L = []
for kind in ("raw", "z", "minmax", "rank"):
    line = [kind]
    for name in ("B0", "B5", "B1"):
        vals, ys, w = [], [], []
        for q in qs:
            g = [r for r in byq[q] if not r["missing"]]
            s = transform([r["sim"] if name == "B0" else r[name] for r in g], kind)
            y = [r["is_gt"] for r in g]
            vals.extend(s); ys.extend(y)
            if 1 <= sum(y) <= len(g) - 1:
                w.append(auc(s, y))
        line.append(f"{name}: pooled={auc(vals,ys):.4f} within={np.mean(w):.4f}")
    L.append("  ".join(line))

txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
