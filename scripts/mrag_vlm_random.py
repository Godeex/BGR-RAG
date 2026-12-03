"""MRAG-Bench matched irrelevant-evidence control.

For each of the 450 questions, build a random-evidence arm with the same image
budget as the provided arm (query image + 5 evidence images), then query the
same reader with the same prompt and decoding parameters as mrag_vlm_core.py.

Donors are drawn from other questions' candidate pools under two constraints:
  1. no hash from the target's own query/retrieved/gt set;
  2. every question that uses a donor hash must have an option set disjoint
     from the target's option set (guards against answer/entity leakage).

Output: logs/mrag_vlm_random.jsonl
"""
import argparse, json, os, re, hashlib
from concurrent.futures import ThreadPoolExecutor
import threading
import ollama

MAN = "data/MRAG-Bench/manifest.json"


def parse_letter(text):
    m = re.findall(r"(?i)(?:answer|final answer|choice)\s*(?:is|:)?\s*\(?([A-D])\)?", text)
    if m:
        return m[-1].upper()
    ls = re.findall(r"\b([A-D])\b", text.upper())
    return ls[-1] if ls else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=MAN)
    ap.add_argument("--ids", default="logs/mrag_ids_450.jsonl")
    ap.add_argument("--ollama_host", default="http://localhost:11434")
    ap.add_argument("--vlm", default="qwen3-vl:4b")
    ap.add_argument("--out", default="logs/mrag_vlm_random.jsonl")
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    man = json.load(open(args.manifest))
    pool_dir = man["pool_dir"]
    by_id = {q["id"]: q for q in man["questions"]}
    ids = [json.loads(l)["id"] for l in open(args.ids) if l.strip()]
    if args.limit:
        ids = ids[: args.limit]

    # hash -> list of option-value sets of every question that uses it
    hash_opts = {}
    for q in man["questions"]:
        opts = frozenset(q["options"].values())
        for h in set(q["retrieved"]) | set(q["gt"]):
            hash_opts.setdefault(h, []).append(opts)

    def disjoint(h, target_opts):
        return all(target_opts.isdisjoint(o) for o in hash_opts.get(h, []))

    def donors_for(q):
        target_opts = frozenset(q["options"].values())
        forbidden = {q["query"]} | set(q["retrieved"]) | set(q["gt"])
        pool = [h for h in hash_opts if h not in forbidden and disjoint(h, target_opts)]
        # deterministic per-question sample
        seed = int(hashlib.sha256(str(q["id"]).encode()).hexdigest()[:16], 16) ^ args.seed
        import random
        rnd = random.Random(seed)
        return rnd.sample(pool, 5) if len(pool) >= 5 else pool

    from PIL import Image
    import io

    def load(h):
        b = open(os.path.join(pool_dir, h + ".bin"), "rb").read()
        im = Image.open(io.BytesIO(b)).convert("RGB")
        im.thumbnail((512, 512))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return buf.getvalue()

    client = ollama.Client(host=args.ollama_host)
    lock = threading.Lock()
    done = [0]
    stat = [0, 0]
    out = open(args.out, "w", encoding="utf-8")

    def run(qid):
        q = by_id[qid]
        o = q["options"]
        base = (f"Question: {q['question']}\nChoices:\nA: {o['A']}\nB: {o['B']}\n"
                f"C: {o['C']}\nD: {o['D']}\n")
        don = donors_for(q)
        imgs = [load(q["query"])] + [load(h) for h in don]
        instr = ("Answer with the option's letter from the given choices directly. "
                 "End with a line: Answer: X")
        try:
            r = client.chat(model=args.vlm, messages=[{"role": "user", "content": instr + "\n" + base,
                                                       "images": imgs}], think=False,
                            options={"temperature": 0.1, "seed": 42, "num_predict": 768,
                                     "num_ctx": 16384})
            msg = r["message"] if isinstance(r, dict) else r.message
            text = (msg.get("content") if isinstance(msg, dict) else msg.content) or ""
            if not text.strip():
                th = (msg.get("thinking") if isinstance(msg, dict) else getattr(msg, "thinking", "")) or ""
                text = th.replace("<think>", "").replace("</think>", "").strip()
        except Exception as e:
            text = f"ERROR {e}"
        pred = parse_letter(text)
        ok = pred == q["answer_choice"]
        row = {"id": qid, "gold": q["answer_choice"], "scenario": q["scenario"],
               "random": pred, "random_ok": ok, "donors": don, "n_images": len(imgs)}
        with lock:
            out.write(json.dumps(row) + "\n")
            out.flush()
            done[0] += 1
            stat[0] += ok
            stat[1] += 1
            if done[0] % 10 == 0:
                print(f"[{done[0]}/{len(ids)}] acc={stat[0]}/{stat[1]}", flush=True)

    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run, ids))
    print(f"random={stat[0]}/{stat[1]}={stat[0]/max(stat[1],1):.3f}")


if __name__ == "__main__":
    main()
