"""Controlled query-composition reweighting with frozen scores."""
import numpy as np
from collections import defaultdict

OUT = "logs/audit_composition.txt"
src = open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
OUT = "logs/audit_composition.txt"
frozen = fit_frozen()
rows = load_rows(CAND, SCORES)
byq = add_R(rows)
for r in rows:
    r["B5"] = float(frozen([r])[0]) if not r["missing"] else np.nan
    r["B1"] = r["generic"] / 100 if r["generic"] is not None else np.nan
qs = [q for q, g in byq.items() if not g[0]["overlap_pilot"]]
kmap = {q: sum(1 for r in byq[q] if not r["missing"] and r["is_gt"]) for q in qs}
rng = np.random.default_rng(2026)


def pooled(qlist, key):
    allr = [r for q in qlist for r in byq[q] if not r["missing"]]
    y = [r["is_gt"] for r in allr]
    s = np.asarray([r[key] for r in allr], float); yy = np.asarray(y, bool)
    p, n = s[yy], s[~yy]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


def within(qlist, key):
    vals = []
    for q in qlist:
        g = [r for r in byq[q] if not r["missing"]]
        y = [r["is_gt"] for r in g]
        if 1 <= sum(y) <= len(g) - 1:
            vals.append(within_auc([r[key] for r in g], y))
    return float(np.mean(vals)) if vals else float("nan")


def within_auc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool)
    p, n = s[y], s[~y]
    return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


def summarize(qlist, label, draws=1):
    ps = {k: [] for k in ("sim", "B5", "B1")}
    ws = {k: [] for k in ("sim", "B5", "B1")}
    for _ in range(draws):
        for k in ps:
            ps[k].append(pooled(qlist, k)); ws[k].append(within(qlist, k))
    out = [label, str(len(qlist))]
    for k in ("sim", "B5", "B1"):
        arr = np.array(ps[k])
        out.append(f"{k}={arr.mean():.4f}" if draws > 1 else f"{k}={arr[0]:.4f}")
    frac = np.mean(np.array(ps["B5"]) > np.array(ps["sim"]))
    out.append(f"B5>B0={frac:.2f}")
    if draws > 1:
        out.append(f"B5 range=[{np.percentile(ps['B5'],2.5):.3f},{np.percentile(ps['B5'],97.5):.3f}]")
    return " ".join(out)


L = []
base = {k: [q for q in qs if kmap[q] == k] for k in range(6)}
L.append(summarize(qs, "original398"))
L.append(summarize([q for q in qs if 1 <= kmap[q] <= 4], "eligible212"))
L.append(summarize([q for q in qs if kmap[q] >= 1], "no_k0_219"))
for label, ks, per in (("balanced_k0_4", range(5), 50), ("balanced_k1_4", range(1, 5), 50),
                       ("balanced_k0_5", range(6), 7)):
    draws = []
    for _ in range(200):
        sel = []
        for k in ks:
            pool = base[k]
            sel.extend([pool[i] for i in rng.integers(0, len(pool), min(per, len(pool)))])
        draws.append(sel)
    # summarize one draw with draws=200 using fixed sel list logic
    allps = {k: [] for k in ("sim", "B5", "B1")}
    for sel in draws:
        for k in allps:
            allps[k].append(pooled(sel, k))
    L.append(f"{label} q={len(draws[0])} " + " ".join(
        f"{k}={np.mean(v):.4f}" for k, v in allps.items()) +
        f" B5>B0={np.mean(np.array(allps['B5'])>np.array(allps['sim'])):.2f}")
txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
