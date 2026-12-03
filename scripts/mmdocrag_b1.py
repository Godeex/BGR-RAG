"""Score MMDocRAG candidate quotes with qwen2.5:14b generic relevance (B1).

Samples questions stratified by domain, scores every candidate quote, writes
logs/mmdocrag_b1_scores.jsonl.
"""
import argparse, json, re
from concurrent.futures import ThreadPoolExecutor
import threading
import ollama

SRC = "logs/mmdocrag_candidates.jsonl"
OUT = "logs/mmdocrag_b1_scores.jsonl"


def parse_score(text):
    m = re.search(r'"score"\s*:\s*(\d{1,3})', text)
    if m:
        return max(0, min(100, int(m.group(1))))
    nums = re.findall(r"\b(\d{1,3})\b", text)
    return max(0, min(100, int(nums[-1]))) if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-domain", type=int, default=60)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--host", default="http://localhost:11434")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(SRC) if json.loads(l)["split"] == "test"]
    import random
    bydom = {}
    for r in rows:
        bydom.setdefault(r["domain"], []).append(r)
    top = sorted(bydom, key=lambda d: -len(bydom[d]))[:4]
    sel = []
    rng = random.Random(20261112)
    for dom in top:
        rs = bydom[dom]
        qids = list(dict.fromkeys(r["qid"] for r in rs))
        rng.shuffle(qids)
        keep = set(qids[: args.per_domain])
        sel.extend([r for r in rs if r["qid"] in keep])
    print(f"questions={len(set(r['qid'] for r in sel))} candidates={len(sel)}")

    client = ollama.Client(host=args.host)
    lock = threading.Lock()
    done = [0]
    out = open(args.out, "w", encoding="utf-8")

    def run(r):
        content = r["content"][:1500]
        prompt = (f"You are judging whether a quoted passage or image description is useful "
                  f"evidence for answering a document question.\nQuestion: {r['question']}\n"
                  f"Candidate evidence: {content}\nHow useful is this candidate for answering "
                  f"the question? Output JSON only: {{\"score\": <integer 0-100>}}")
        try:
            resp = client.chat(model="qwen2.5:14b",
                               messages=[{"role": "user", "content": prompt}],
                               options={"temperature": 0.1, "num_predict": 32, "num_ctx": 4096})
            msg = resp["message"] if isinstance(resp, dict) else resp.message
            text = (msg.get("content") if isinstance(msg, dict) else msg.content) or ""
        except Exception as e:
            text = f"ERROR {e}"
        sc = parse_score(text)
        with lock:
            out.write(json.dumps({"qid": r["qid"], "quote_id": r["quote_id"], "score": sc}) + "\n")
            out.flush()
            done[0] += 1
            if done[0] % 200 == 0:
                print(f"{done[0]}/{len(sel)}", flush=True)

    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run, sel))
    print("done")


if __name__ == "__main__":
    main()
