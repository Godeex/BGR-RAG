"""Matched-information B1: generic relevance prompt plus the answer options."""
import json, re, threading
from concurrent.futures import ThreadPoolExecutor
import ollama

CAND = "logs/rcmr_l2_candidates.jsonl"
CAPS = "logs/mrag_caption_cache.json"
OUT = "logs/rcmr_l2_b1_options.jsonl"
caps = json.load(open(CAPS))
rows = [json.loads(l) for l in open(CAND)]
client = ollama.Client(host="http://localhost:11434", timeout=300)
lock = threading.Lock(); done = [0]
import os
done_set = set()
if os.path.exists(OUT):
    for line in open(OUT):
        d = json.loads(line)
        done_set.add((d["qid"], d["candidate"]))
rows = [r for r in rows if (r["qid"], r["candidate"]) not in done_set]
res = open(OUT, "a")

PROMPT = """You are judging whether a candidate image is useful evidence for answering a multiple-choice question.
Question: {question}
Options: {options}
Query image description: {query_caption}
Candidate image description: {candidate_caption}
How useful is this candidate for answering the question? Consider whether it shows the same object and the visual attribute the question asks about.
Output JSON only: {{"score": <integer 0-100>, "reason": "<one short sentence>"}}"""


def parse_json(t):
    for m in reversed(re.findall(r"\{.*?\}", t, re.S)):
        try:
            return json.loads(m)
        except Exception:
            pass
    return None


def ask(p):
    r = client.chat(model="qwen2.5:14b", messages=[{"role": "user", "content": p}],
                    think=False, options={"temperature": 0.1, "seed": 42, "num_predict": 64, "num_ctx": 2048})
    m = r["message"] if isinstance(r, dict) else r.message
    return (m.get("content") if isinstance(m, dict) else m.content) or ""


def clamp(v):
    try:
        return max(0, min(100, float(v)))
    except Exception:
        return None


def work(row):
    qc = caps.get(row["query"], ""); cc = caps.get(row["candidate"], "")
    g = parse_json(ask(PROMPT.format(question=row["question"], options=row["options"],
                                     query_caption=qc, candidate_caption=cc)))
    o = {"qid": row["qid"], "candidate": row["candidate"],
         "score": clamp(g.get("score")) if g else None}
    with lock:
        res.write(json.dumps(o) + "\n"); res.flush(); done[0] += 1
        if done[0] % 100 == 0:
            print(f"[{done[0]}/{len(rows)}]", flush=True)


with ThreadPoolExecutor(max_workers=8) as ex:
    list(ex.map(work, rows))
res.close()
print("scored", len(rows))
