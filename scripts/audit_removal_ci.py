"""P0-U1: k=0 / k=5 removal with question-clustered bootstrap."""
import numpy as np

OUT = "logs/audit_removal_ci.txt"
src = open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
OUT = "logs/audit_removal_ci.txt"
frozen = fit_frozen()
rows = load_rows(CAND, SCORES)
byq = add_R(rows)
for r in rows:
    r["B5"] = float(frozen([r])[0]) if not r["missing"] else np.nan
qs = [q for q, g in byq.items() if not g[0]["overlap_pilot"]]
rng = np.random.default_rng(2026)


def stats(qlist):
    allr = [r for q in qlist for r in byq[q] if not r["missing"]]
    y = [r["is_gt"] for r in allr]
    d0 = auc([r["sim"] for r in allr], y); d5 = auc([r["B5"] for r in allr], y)
    nw = sum(sum(1 for r in g if r["is_gt"]) * sum(1 for r in g if not r["is_gt"])
             for g in ([x for x in byq[q] if not x["missing"]] for q in qlist))
    return d0, d5, d5 - d0, nw, len(allr), sum(y)


def boot(qlist, reps=2000):
    diff = []
    for _ in range(reps):
        sel = [qlist[i] for i in rng.integers(0, len(qlist), len(qlist))]
        allr = [r for q in sel for r in byq[q] if not r["missing"]]
        y = [r["is_gt"] for r in allr]
        diff.append(auc([r["B5"] for r in allr], y) - auc([r["sim"] for r in allr], y))
    arr = np.array(diff)
    return np.percentile(arr, [2.5, 97.5]), 2 * min((arr <= 0).mean(), (arr >= 0).mean())


kmap = {q: sum(1 for r in byq[q] if not r["missing"] and r["is_gt"]) for q in qs}
sets = {
    "full398": qs,
    "remove_k0": [q for q in qs if kmap[q] > 0],
    "remove_k5": [q for q in qs if kmap[q] < 5],
    "eligible212": [q for q in qs if 1 <= kmap[q] <= 4],
}
L = ["subset q Nc B0 B5 dPooled CI p Nw"]
for name, qs2 in sets.items():
    b0, b5, d, nw, nc, npos = stats(qs2)
    (lo, hi), p = boot(qs2)
    L.append(f"{name}: q={len(qs2)} Nc={nc} B0={b0:.4f} B5={b5:.4f} d={d:+.4f} "
             f"[{lo:+.4f},{hi:+.4f}] p={min(1,p):.4f} Nw={nw}")
txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
