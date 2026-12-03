"""Export the MRAG-Bench image pool and a per-question manifest.

Pool = union of query images, provided retrieved images and gt images across all
1,353 questions, deduplicated by content hash. The manifest records, per question,
the hash of its query image and the hashes of its gt / retrieved sets so that
retrieval can exclude the query image itself (no leakage).
"""
import glob
import hashlib
import json
import os
from collections import Counter

import pandas as pd

DATA = "data/MRAG-Bench"
POOL = os.path.join(DATA, "pool")
OUT = os.path.join(DATA, "manifest.json")


def h(obj):
    b = obj["bytes"] if isinstance(obj, dict) else bytes(obj)
    return hashlib.sha1(b).hexdigest()


def save(obj, path):
    b = obj["bytes"] if isinstance(obj, dict) else bytes(obj)
    with open(path, "wb") as f:
        f.write(b)


def main():
    os.makedirs(POOL, exist_ok=True)
    questions = []
    seen = set()
    for f in sorted(glob.glob(os.path.join(DATA, "test-*.parquet"))):
        df = pd.read_parquet(f, columns=["id", "scenario", "image_type", "question",
                                         "A", "B", "C", "D", "answer_choice",
                                         "image", "gt_images", "retrieved_images"])
        for r in df.to_dict("records"):
            qh = h(r["image"])
            gts = [h(x) for x in r["gt_images"]]
            rets = [h(x) for x in r["retrieved_images"]]
            for item, hh in [(r["image"], qh)] + [(x, h(x)) for x in r["gt_images"]] + \
                            [(x, h(x)) for x in r["retrieved_images"]]:
                if hh not in seen:
                    seen.add(hh)
                    save(item, os.path.join(POOL, hh + ".bin"))
            questions.append({
                "id": int(r["id"]), "scenario": r["scenario"], "image_type": r["image_type"],
                "question": r["question"], "options": {c: r[c] for c in "ABCD"},
                "answer_choice": r["answer_choice"],
                "query": qh, "gt": gts, "retrieved": rets,
            })
    json.dump({"pool_dir": POOL, "n_images": len(seen), "questions": questions},
              open(OUT, "w"))
    print(f"pool images: {len(seen)}; questions: {len(questions)}")
    print("scenarios:", dict(Counter(q["scenario"] for q in questions)))


if __name__ == "__main__":
    main()
