"""P0-B5: calibration ablation (B5 without sibling term R)."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

OUT = "logs/audit_b5_ablation.txt"
src = open("scripts/rcmr_l2_analyze.py").read().split("L=[]")[0]
exec(src)
OUT = "logs/audit_b5_ablation.txt"

rows = load_rows(CAND, SCORES)
byq = add_R(rows)
p0 = load_rows(P0C, P0S)
add_R(p0)
dev = [r for r in p0 if r.get("split") == "dev" and not r["missing"]]


def fit(keys):
    X = np.array([[r[k] for k in keys] for r in dev], float)
    y = np.array([r["is_gt"] for r in dev], int)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X), y)
    return lambda rr: clf.predict_proba(sc.transform(np.array([[r[k] for k in keys] for r in rr], float)))[:, 1]


f_esa = fit(["E", "S", "A"])
f_esar = fit(["E", "S", "A", "R"])
for r in rows:
    if not r["missing"]:
        r["B5"] = float(f_esar([r])[0])
        r["B5_esa"] = float(f_esa([r])[0])
qs = [q for q, g in byq.items() if not g[0]["overlap_pilot"]]


def auc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool)
    p, n = s[y], s[~y]
    return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


def ndcg(gains, k):
    d = sum((1.0 if x else 0.0) / np.log2(i + 2) for i, x in enumerate(gains[:k]))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(k, sum(gains))))
    return d / idcg if idcg else 0.0


def met(key):
    allr = [r for q in qs for r in byq[q] if not r["missing"]]
    y = [r["is_gt"] for r in allr]
    pooled = auc([r[key] for r in allr], y)
    w, p1, p3, n3 = [], 0.0, 0.0, 0.0
    for q in qs:
        g = [r for r in byq[q] if not r["missing"]]
        yq = [r["is_gt"] for r in g]; k = sum(yq)
        if 1 <= k <= len(g) - 1:
            w.append(auc([r[key] for r in g], yq))
        order = sorted(g, key=lambda r: -r[key]); gains = [r["is_gt"] for r in order]
        p1 += float(gains[0]); p3 += sum(gains[:3]) / 3; n3 += ndcg(gains, 3)
    return pooled, float(np.mean(w)), p1 / len(qs), p3 / len(qs), n3 / len(qs)


L = ["L2 primary 398; B5 fit on 45 dev questions"]
for name, key in (("B0", "sim"), ("B5 (E+S+A+R)", "B5"), ("B5 without R (E+S+A)", "B5_esa")):
    p, w, p1, p3, n3 = met(key)
    L.append(f"{name}: pooled={p:.4f} within={w:.4f} P@1={p1:.4f} P@3={p3:.4f} nDCG={n3:.4f}")
L.append("")
for name, key in (("with R", "B5"), ("without R", "B5_esa")):
    p, w, *_ = met(key)
    p0_, w0, *_ = met("sim")
    L.append(f"B5-B0 {name}: pooled={p-p0_:+.4f} within={w-w0:+.4f}")
txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
