"""P0 step 2: score each candidate with the frozen prompts (B1 generic, B2-B5 factors)."""
import json, re, threading
from concurrent.futures import ThreadPoolExecutor
import ollama

CAND = "logs/rcmr_p0_candidates.jsonl"
CAPS = "logs/mrag_caption_cache.json"
OUT = "logs/rcmr_p0_scores.jsonl"

caps = json.load(open(CAPS))
rows = [json.loads(l) for l in open(CAND)]
client = ollama.Client(host="http://localhost:11434", timeout=300)
lock = threading.Lock(); done = [0]
res = open(OUT, "w")

P_GENERIC = """You are judging whether a candidate image is useful evidence for answering a multiple-choice question.
Question: {question}
Query image description: {query_caption}
Candidate image description: {candidate_caption}
How useful is this candidate for answering the question? Consider whether it shows the same object and the visual attribute the question asks about.
Output JSON only: {{"score": <integer 0-100>, "reason": "<one short sentence>"}}"""

P_FACTORS = """You are scoring a candidate image as evidence for a multiple-choice question.
Question: {question}
Options: {options}
Query image description: {query_caption}
Candidate image description: {candidate_caption}

Score three aspects INDEPENDENTLY, each 0-100:
1. entity_consistency (E): does the candidate show the same object/instance as the query image?
2. state_consistency (S): does the candidate show the same relevant visual state (pose, angle, deformation, occlusion, time change) that the question is about?
3. attribute_match (A): does the candidate actually display the attribute the question asks about (e.g. the damaged part, the specific view, the object part needed to decide)?
Use 0 = clearly no, 50 = uncertain/partially, 100 = clearly yes. Do not let one score compensate for another.

Output JSON only:
{{"entity_consistency": <0-100>, "state_consistency": <0-100>, "attribute_match": <0-100>, "reason": "<one short sentence>"}}"""


def parse_json(txt):
    for m in reversed(re.findall(r"\{.*?\}", txt, re.S)):
        try: return json.loads(m)
        except Exception: continue
    return None


def ask(prompt):
    r = client.chat(model="qwen2.5:14b", messages=[{"role": "user", "content": prompt}],
                    think=False, options={"temperature": 0.1, "seed": 42, "num_predict": 256})
    msg = r["message"] if isinstance(r, dict) else r.message
    return (msg.get("content") if isinstance(msg, dict) else msg.content) or ""


def clamp(v):
    try: return max(0, min(100, float(v)))
    except Exception: return None


def work(row):
    qc = caps.get(row["query"], ""); cc = caps.get(row["candidate"], "")
    out = {"qid": row["qid"], "split": row["split"], "candidate": row["candidate"], "is_gt": row["is_gt"]}
    g = parse_json(ask(P_GENERIC.format(question=row["question"], query_caption=qc, candidate_caption=cc)))
    out["generic"] = clamp(g.get("score")) if g else None
    f = parse_json(ask(P_FACTORS.format(question=row["question"], options=row["options"],
                                        query_caption=qc, candidate_caption=cc)))
    out["E"] = clamp(f.get("entity_consistency")) if f else None
    out["S"] = clamp(f.get("state_consistency")) if f else None
    out["A"] = clamp(f.get("attribute_match")) if f else None
    out["ok"] = all(out[k] is not None for k in ("generic", "E", "S", "A"))
    with lock:
        res.write(json.dumps(out) + "\n"); res.flush(); done[0] += 1
        if done[0] % 25 == 0:
            print(f"[{done[0]}/{len(rows)}] ok={sum(1 for _ in [])}", flush=True)


with ThreadPoolExecutor(max_workers=3) as ex:
    list(ex.map(work, rows))
res.close()
print("scored", len(rows))
