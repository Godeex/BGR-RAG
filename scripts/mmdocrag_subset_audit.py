"""Representativeness audit of the MMDocRAG B1 subset."""
import json
from collections import Counter
import numpy as np

SRC = "logs/mmdocrag_candidates.jsonl"
B1 = "logs/mmdocrag_b1_scores.jsonl"
OUT = "logs/mmdocrag_subset_audit.txt"

rows = [json.loads(l) for l in open(SRC)]
b1 = {}
for line in open(B1):
    r = json.loads(line)
    b1[(r["qid"], r["quote_id"])] = r["score"]

source = {}
for split, path in (("dev", "data/MMDocRAG/dev_20.jsonl"),
                    ("test", "data/MMDocRAG/evaluation_20.jsonl")):
    for line in open(path):
        d = json.loads(line)
        source[f"{split}_{d['q_id']}"] = d

byq = {}
meta = {}
for r in rows:
    byq.setdefault(r["qid"], []).append(r)
    meta[r["qid"]] = r

scored = sorted({q for q, _ in b1})
complete = [q for q in scored
            if all(x["content"].strip() and (q, x["quote_id"]) in b1 for x in byq[q])]
cset = set(complete)


def feats(q):
    g = byq[q]
    return dict(n=len(g), k=sum(x["is_gt"] for x in g),
                qlen=len(meta[q]["question"]), qwords=len(meta[q]["question"].split()),
                doc=meta[q]["doc"], domain=meta[q]["domain"], qtype=source[q]["question_type"],
                mods=source[q]["evidence_modality_type"])


A = [feats(q) for q in complete]
B = [feats(q) for q in byq if q.startswith("test_") and q not in cset]
L = [f"B1 subset representativeness: scored={len(scored)} complete={len(complete)} "
     f"rest={len(B)}", ""]
for name in ("n", "k", "qlen", "qwords"):
    a = np.array([x[name] for x in A], float)
    b = np.array([x[name] for x in B], float)
    smd = (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    L.append(f"{name}: subset mean={a.mean():.2f} med={np.median(a):.1f} | "
             f"rest mean={b.mean():.2f} med={np.median(b):.1f} | SMD={smd:+.3f}")
L.append(f"docs: subset={len({x['doc'] for x in A})} rest={len({x['doc'] for x in B})}")

for key in ("domain", "qtype"):
    ca, cb = Counter(x[key] for x in A), Counter(x[key] for x in B)
    L.append(f"\n{key}:")
    for v in sorted(set(ca) | set(cb), key=lambda x: -(ca[x] + cb[x])):
        L.append(f"  {v}: subset {ca[v]/len(A):.3f} rest {cb[v]/len(B):.3f}")

mods_a = Counter(m for x in A for m in x["mods"])
mods_b = Counter(m for x in B for m in x["mods"])
L.append("\nmodality types (questions):")
for v in sorted(set(mods_a) | set(mods_b)):
    L.append(f"  {v}: subset {mods_a[v]/len(A):.3f} rest {mods_b[v]/len(B):.3f}")

txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
