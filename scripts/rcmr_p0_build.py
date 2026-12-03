"""P0 step 1: build the candidate table, labels, dev/test split, and missing-caption list."""
import json, random
from collections import defaultdict, Counter

MAN = "data/MRAG-Bench/manifest.json"
PILOT = "logs/mrag_pilot.jsonl"
CAPS = "logs/mrag_caption_cache.json"
OUT = "logs/rcmr_p0_candidates.jsonl"
MISSING = "logs/rcmr_p0_missing_captions.json"

man = json.load(open(MAN)); by = {q["id"]: q for q in man["questions"]}
caps = json.load(open(CAPS))
ids = [json.loads(l)["id"] for l in open(PILOT) if l.strip()]

# stratified question-level split: 1/3 dev per scenario, seed 7
by_scen = defaultdict(list)
for qid in ids: by_scen[by[qid]["scenario"]].append(qid)
rng = random.Random(7)
split = {}
for scen, qs in by_scen.items():
    qs = sorted(qs); rng.shuffle(qs)
    k = max(1, round(len(qs) / 3))
    for q in qs[:k]: split[q] = "dev"
    for q in qs[k:]: split[q] = "test"

rows, missing = [], set()
for qid in ids:
    q = by[qid]; gts = set(q["gt"])
    for h in q["retrieved"]:
        has = h in caps and bool(str(caps[h]).strip())
        rows.append({"qid": qid, "scenario": q["scenario"], "split": split[qid],
                     "candidate": h, "is_gt": h in gts, "has_caption": has,
                     "query": q["query"], "question": q["question"],
                     "options": q["options"]})
        if not has: missing.add(h)

open(OUT, "w").write("\n".join(json.dumps(r) for r in rows))
json.dump(sorted(missing), open(MISSING, "w"))
pos = sum(r["is_gt"] for r in rows)
print(f"candidates={len(rows)} pos={pos} ({pos/len(rows):.1%}) neg={len(rows)-pos}")
print("split questions:", Counter(split.values()), "| candidates:", Counter(r['split'] for r in rows))
print("per-question candid.:", Counter(Counter(r['qid'] for r in rows).values()))
print(f"missing captions: {len(missing)}")
print("positives by split:", Counter(r['split'] for r in rows if r['is_gt']))
