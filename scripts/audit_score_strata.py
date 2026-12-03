"""Score distributions by query positive-count stratum (k=0..5)."""
import numpy as np
from collections import defaultdict

OUT = "logs/audit_score_strata.txt"
src = open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
OUT = "logs/audit_score_strata.txt"
frozen = fit_frozen()
rows = load_rows(CAND, SCORES)
byq = add_R(rows)
for r in rows:
    r["B5"] = float(frozen([r])[0]) if not r["missing"] else np.nan
qs = [q for q, g in byq.items() if not g[0]["overlap_pilot"]]
kmap = {q: sum(1 for r in byq[q] if not r["missing"] and r["is_gt"]) for q in qs}

L = ["k q n meanB0_neg meanB5_neg meanB0_pos meanB5_pos"]
for k in range(6):
    qq = [q for q in qs if kmap[q] == k]
    neg = [r for q in qq for r in byq[q] if not r["missing"] and not r["is_gt"]]
    pos = [r for q in qq for r in byq[q] if not r["missing"] and r["is_gt"]]
    mb0n = np.mean([r["sim"] for r in neg]) if neg else float("nan")
    mb5n = np.mean([r["B5"] for r in neg]) if neg else float("nan")
    mb0p = np.mean([r["sim"] for r in pos]) if pos else float("nan")
    mb5p = np.mean([r["B5"] for r in pos]) if pos else float("nan")
    L.append(f"{k} {len(qq)} {len(neg)} {mb0n:.4f} {mb5n:.4f} {mb0p:.4f} {mb5p:.4f}")

# cross-query discrimination between k=0 negatives and positives from k>=1
k0neg = [r for q in qs if kmap[q] == 0 for r in byq[q] if not r["missing"]]
pos = [r for q in qs if kmap[q] >= 1 for r in byq[q] if not r["missing"] and r["is_gt"]]
k0neg_s = np.array([r["sim"] for r in k0neg]); k0neg_5 = np.array([r["B5"] for r in k0neg])
pos_s = np.array([r["sim"] for r in pos]); pos_5 = np.array([r["B5"] for r in pos])


def auc_cross(a, b):
    return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))


L.append("")
L.append(f"k0 negatives={len(k0neg)}, positives from k>=1={len(pos)}")
L.append(f"cross B0 (pos>k0neg)={auc_cross(pos_s,k0neg_s):.4f} cross B5={auc_cross(pos_5,k0neg_5):.4f}")
txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
