"""Reproduce the 450-question MRAG-Bench sample used in the paper.

The sample is stratified by scenario (50 questions per scenario) and drawn in
manifest order with a fixed seed.  Running this script on the manifest produced
by ``mrag_pool.py`` reproduces the paper's question set exactly.
"""
import argparse
import json
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/MRAG-Bench/manifest.json")
    ap.add_argument("--per-scenario", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="logs/mrag_ids_450.jsonl")
    args = ap.parse_args()

    man = json.load(open(args.manifest))
    questions = man["questions"]
    scenarios = list(dict.fromkeys(q["scenario"] for q in questions))

    rng = random.Random(args.seed)
    ids = []
    for scenario in scenarios:
        pool = [q["id"] for q in questions if q["scenario"] == scenario]
        if len(pool) < args.per_scenario:
            raise ValueError(
                f"scenario {scenario!r} has {len(pool)} questions, "
                f"fewer than --per-scenario={args.per_scenario}"
            )
        ids.extend(rng.sample(pool, args.per_scenario))

    with open(args.out, "w", encoding="utf-8") as f:
        for qid in ids:
            f.write(json.dumps({"id": qid}) + "\n")

    print(f"wrote {len(ids)} ids to {args.out}")
    print("scenario counts:")
    counts = {}
    for qid in ids:
        q = next(x for x in questions if x["id"] == qid)
        counts[q["scenario"]] = counts.get(q["scenario"], 0) + 1
    for scenario in scenarios:
        print(f"  {scenario}: {counts[scenario]}")


if __name__ == "__main__":
    main()
