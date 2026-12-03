"""Recompute directional and conservative Holm adjustments from raw bootstrap p-values."""
import numpy as np
from scipy.stats import binomtest

OUT = "logs/audit_holm.txt"
src = open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
OUT = "logs/audit_holm.txt"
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
    return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


def ndcg(gains, k):
    d = sum((1.0 if x else 0.0) / np.log2(i + 2) for i, x in enumerate(gains[:k]))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(k, sum(gains))))
    return d / idcg if idcg else 0.0


rng = np.random.default_rng(2026)
g0, g5, g1 = [], [], []
w5, w1 = [], []
p1_0, p1_5, p1_1 = [], [], []
p3_0, p3_5, p3_1 = [], [], []
n3_0, n3_5, n3_1 = [], [], []
for q in qs:
    g = [r for r in byq[q] if not r["missing"]]
    yq = [r["is_gt"] for r in g]
    for key, p1, p3, n3 in (("sim", p1_0, p3_0, n3_0), ("B5", p1_5, p3_5, n3_5), ("B1", p1_1, p3_1, n3_1)):
        order = sorted(g, key=lambda r: -r[key]); gains = [r["is_gt"] for r in order]
        p1.append(float(gains[0])); p3.append(sum(gains[:3]) / 3); n3.append(ndcg(gains, 3))
    if 1 <= sum(yq) <= len(g) - 1:
        w5.append(auc([r["B5"] for r in g], yq) - auc([r["sim"] for r in g], yq))
        w1.append(auc([r["B5"] for r in g], yq) - auc([r["B1"] for r in g], yq))

# bootstrap draws of global AUC differences and within mean differences
bg5, bg1, bw5, bw1 = [], [], [], []
for _ in range(2000):
    sel = [qs[i] for i in rng.integers(0, len(qs), len(qs))]
    allr = [r for q in sel for r in byq[q] if not r["missing"]]
    y = [r["is_gt"] for r in allr]
    bg5.append(auc([r["B5"] for r in allr], y) - auc([r["sim"] for r in allr], y))
    bg1.append(auc([r["B5"] for r in allr], y) - auc([r["B1"] for r in allr], y))
    d5, d1 = [], []
    for q in sel:
        g = [r for r in byq[q] if not r["missing"]]
        yq = [r["is_gt"] for r in g]
        if 1 <= sum(yq) <= len(g) - 1:
            a0 = auc([r["sim"] for r in g], yq); a5 = auc([r["B5"] for r in g], yq); a1 = auc([r["B1"] for r in g], yq)
            d5.append(a5 - a0); d1.append(a5 - a1)
    bw5.append(np.mean(d5)); bw1.append(np.mean(d1))

bg5, bg1, bw5, bw1 = map(np.array, (bg5, bg1, bw5, bw1))
p_two = lambda d: min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
p_one_gt = lambda d: float((d <= 0).mean())   # H1: d > 0
p_one_lt = lambda d: float((d >= 0).mean())   # H1: d < 0


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps); run = 0.0; m = len(ps)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


# Paired bootstrap p-values for P@K/nDCG and McNemar for P@1
def boot_p(a, b, reps=2000):
    d = np.array(a) - np.array(b)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)]
    return min(1.0, 2 * min((np.array(bs) <= 0).mean(), (np.array(bs) >= 0).mean()))


p_p1 = boot_p(p1_5, p1_0); p_p3 = boot_p(p3_5, p3_0); p_n3 = boot_p(n3_5, n3_0)
p_b1p1 = binomtest(25, 67, 0.5).pvalue  # B5 vs B1 P@1 discordant 42/25 (two-sided exact)
ps8 = [p_two(bg5), p_two(bw5), p_p1, p_p3, p_n3, p_two(bg1), p_two(bw1), p_b1p1]
h8 = holm(ps8)
ps2 = [p_one_gt(bg5), p_one_lt(bw5)]
h2 = holm(ps2)

L = [
    f"raw two-sided pooled={p_two(bg5):.4f} within={p_two(bw5):.4f}",
    f"raw one-sided pooled={p_one_gt(bg5):.4f} within={p_one_lt(bw5):.4f}",
    f"directional Holm m=2: {h2[0]:.4f}, {h2[1]:.4f}",
    "eight-test raw: " + ", ".join(f"{p:.4f}" for p in ps8),
    "eight-test Holm: " + ", ".join(f"{p:.4f}" for p in h8),
]
txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
