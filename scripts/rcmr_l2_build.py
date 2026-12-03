"""L2 confirm: build the 2250-candidate table for the 450-question set."""
import json
from collections import Counter

MAN="data/MRAG-Bench/manifest.json"
IDS="logs/mrag_ids_450.jsonl"; PILOT="logs/mrag_pilot.jsonl"
CAPS="logs/mrag_caption_cache.json"; OUT="logs/rcmr_l2_candidates.jsonl"
MISS="logs/rcmr_l2_missing_captions.json"

man=json.load(open(MAN)); by={q["id"]:q for q in man["questions"]}
ids=[json.loads(l)["id"] for l in open(IDS)]
pilot={json.loads(l)["id"] for l in open(PILOT)}
caps=json.load(open(CAPS))
rows=[]; missing=set()
for qid in ids:
    q=by[qid]; gts=set(q["gt"])
    for h in q["retrieved"]:
        has=h in caps and bool(str(caps[h]).strip())
        rows.append({"qid":qid,"scenario":q["scenario"],"candidate":h,"is_gt":h in gts,
                     "has_caption":has,"overlap_pilot":qid in pilot,
                     "query":q["query"],"question":q["question"],"options":q["options"]})
        if not has: missing.add(h)
open(OUT,"w").write("\n".join(json.dumps(r) for r in rows))
json.dump(sorted(missing),open(MISS,"w"))
print(f"questions={len(ids)} candidates={len(rows)} positives={sum(r['is_gt'] for r in rows)}")
print("overlap_pilot questions:",sum(1 for q in ids if q in pilot))
print("captions available:",sum(r['has_caption'] for r in rows),"/",len(rows),"| unique missing:",len(missing))
print("per-question candidates:",Counter(Counter(r['qid'] for r in rows).values()))
