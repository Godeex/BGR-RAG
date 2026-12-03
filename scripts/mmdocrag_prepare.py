"""Build MMDocRAG candidate table for external L1/L2 audit."""
import json, sys

SPLITS = {
    "dev": "data/MMDocRAG/dev_20.jsonl",
    "test": "data/MMDocRAG/evaluation_20.jsonl",
}
OUT = "logs/mmdocrag_candidates.jsonl"

rows = []
for split, path in SPLITS.items():
    for line in open(path):
        d = json.loads(line)
        qid = f"{split}_{d['q_id']}"
        gold = set(d["gold_quotes"])
        for q in d["text_quotes"] + d["img_quotes"]:
            content = q.get("text") if q.get("type") == "text" else q.get("img_description")
            rows.append({
                "qid": qid,
                "split": split,
                "doc": d["doc_name"],
                "domain": d["domain"],
                "question": d["question"],
                "quote_id": q["quote_id"],
                "modality": q["type"],
                "content": content or "",
                "is_gt": q["quote_id"] in gold,
            })

with open(OUT, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

qs = {}
for r in rows:
    qs.setdefault(r["qid"], [r["split"], 0, 0])
    qs[r["qid"]][1] += 1
    qs[r["qid"]][2] += int(r["is_gt"])
print(f"candidates={len(rows)} questions={len(qs)} "
      f"eligible={sum(1 for _, n, k in qs.values() if 1 <= k <= n - 1)}")
print(f"empty content={sum(1 for r in rows if not r['content'].strip())}")
