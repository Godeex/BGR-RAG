"""Same-subset B1-B0 comparison on MMDocRAG with question-clustered bootstrap."""
import json
import numpy as np
from scipy.stats import rankdata

z = np.load("logs/mmdocrag_emb.npz", allow_pickle=True)
cand, Q, qids = z["cand"], z["Q"], list(z["qids"])
qid = list(z["qid"])
quote = list(z["quote_id"])
is_gt = z["is_gt"].astype(bool)
content = z["content"]
qpos = {q: i for i, q in enumerate(qids)}
b0 = np.einsum("ij,ij->i", cand, Q[[qpos[q] for q in qid]])
valid = np.array([bool(str(c).strip()) for c in content])

b1 = {}
for line in open("logs/mmdocrag_b1_scores.jsonl"):
    r = json.loads(line)
    b1[(r["qid"], r["quote_id"])] = r["score"]
v1 = np.array([b1.get((q, qi), np.nan) for q, qi in zip(qid, quote)])

# questions with complete B1 coverage and valid contents
groups = {}
for i, q in enumerate(qid):
    groups.setdefault(q, []).append(i)
subset = [q for q, idx in groups.items()
          if all(valid[i] and np.isfinite(v1[i]) for i in idx)]
nq = len(subset)
ncand = sum(len(groups[q]) for q in subset)
npos = sum(int(is_gt[groups[q]].sum()) for q in subset)
print(f"subset questions={nq} candidates={ncand} positives={npos}")
# verify identical candidate sets and complete scores for both signals
for q in subset:
    idx = groups[q]
    assert np.all(valid[idx]) and np.all(np.isfinite(v1[idx]))
    assert len(set(idx)) == len(idx)
print("same-set check: every question uses the identical candidate list for B0 and B1")


def auc(s, y):
    r = rankdata(s)
    p = int(y.sum())
    n = len(y) - p
    if p == 0 or n == 0:
        return None
    return (r[y].sum() - p * (p + 1) / 2) / (p * n)


def metrics(qs):
    idx = [i for q in qs for i in groups[q]]
    y = is_gt[idx]
    out = {}
    for name, v in (("B0", b0), ("B1", v1)):
        pooled = auc(v[idx], y)
        w = []
        for q in qs:
            ii = groups[q]
            yq = is_gt[ii]
            if 1 <= yq.sum() <= len(ii) - 1:
                a = auc(v[ii], yq)
                if a is not None:
                    w.append(a)
        out[name] = (pooled, float(np.mean(w)))
    return out


m = metrics(subset)
print(f"B0 pooled={m['B0'][0]:.4f} within={m['B0'][1]:.4f}")
print(f"B1 pooled={m['B1'][0]:.4f} within={m['B1'][1]:.4f}")
print(f"diff pooled={m['B1'][0]-m['B0'][0]:+.4f} within={m['B1'][1]-m['B0'][1]:+.4f}")

rng = np.random.default_rng(5)
dp, dw = [], []
for _ in range(2000):
    qs = [subset[i] for i in rng.integers(0, len(subset), len(subset))]
    mm = metrics(qs)
    dp.append(mm["B1"][0] - mm["B0"][0])
    dw.append(mm["B1"][1] - mm["B0"][1])
print(f"bootstrap pooled [{np.percentile(dp,2.5):+.4f},{np.percentile(dp,97.5):+.4f}]")
print(f"bootstrap within [{np.percentile(dw,2.5):+.4f},{np.percentile(dw,97.5):+.4f}]")
