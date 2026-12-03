"""MMDocRAG external L1/L2 audit: pooled vs within-query discrimination.

Inputs: logs/mmdocrag_emb.npz (B0 cosine) and optionally
logs/mmdocrag_b1_scores.jsonl (LLM relevance). Computes pooled AUC,
mean within-query AUC, pair decomposition, P@1 and Recall@5.

Output: logs/mmdocrag_analysis.txt
"""
import json, sys
import numpy as np
from scipy.stats import rankdata

EMB = "logs/mmdocrag_emb.npz"
B1 = "logs/mmdocrag_b1_scores.jsonl"
OUT = "logs/mmdocrag_analysis.txt"

z = np.load(EMB, allow_pickle=True)
cand, Q, qids = z["cand"], z["Q"], list(z["qids"])
qid = list(z["qid"])
is_gt = z["is_gt"].astype(bool)
content = z["content"]
qpos = {q: i for i, q in enumerate(qids)}

# B0 = cosine(question, candidate)
b0 = np.einsum("ij,ij->i", cand, Q[[qpos[q] for q in qid]])
valid = np.array([bool(str(c).strip()) for c in content])

scores = {"B0": b0}
if B1 and __import__("os").path.exists(B1):
    s1 = {(r["qid"], r["quote_id"]): float(r["score"])
          for r in (json.loads(l) for l in open(B1))}
    v = np.array([s1.get((q, qi), np.nan) for q, qi in zip(qid, list(z["quote_id"]))])
    scores["B1"] = v

groups = {}
for i, q in enumerate(qid):
    groups.setdefault(q, []).append(i)


def auc_rank(s, y):
    r = rankdata(s)
    p = int(y.sum())
    n = len(y) - p
    if p == 0 or n == 0:
        return None
    return (r[y].sum() - p * (p + 1) / 2) / (p * n)


lines = []
for name, sv in scores.items():
    ok = valid & np.isfinite(sv)
    g = {q: [i for i in idx if ok[i]] for q, idx in groups.items()}
    g = {q: idx for q, idx in g.items() if idx}
    all_idx = [i for idx in g.values() for i in idx]
    y = is_gt[all_idx]
    pooled = auc_rank(sv[all_idx], y)
    nw = nc = 0
    w_auc = []
    p1 = r5 = 0.0
    for q, idx in g.items():
        yq = is_gt[idx]
        k = int(yq.sum())
        n = len(idx)
        if 1 <= k <= n - 1:
            a = auc_rank(sv[idx], yq)
            if a is not None:
                w_auc.append(a)
                nw += k * (n - k)
        nc += k * (n - k)
        order = np.argsort(-sv[idx])
        gains = yq[order]
        p1 += float(gains[0])
        r5 += float(gains[:5].sum() / max(1, k))
    P = int(y.sum())
    N = len(y)
    nc = P * (N - P) - nw
    aw = float(np.mean(w_auc))
    ac = (pooled * (P * (N - P)) - nw * aw) / nc if nc else float("nan")
    lines.append(f"=== {name} ===")
    lines.append(f"questions={len(g)} candidates={N} positives={P} "
                 f"eligible={len(w_auc)} pooled={pooled:.4f} within={aw:.4f} "
                 f"Nw={nw} Nc={nc} within_share={nw/(P*(N-P)):.4%}")
    lines.append(f"cross={ac:.4f} P@1={p1/len(g):.4f} Recall@5={r5/len(g):.4f}")

txt = "\n".join(lines)
open(OUT, "w").write(txt + "\n")
print(txt)
