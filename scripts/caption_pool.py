"""Caption the images used by the paper with the frozen reader/scorer VLM.

Captions are cached by image-content hash and shared by the text scorers.  The
prompt and generation settings are the ones used for the reported experiments:
Qwen3-VL-4B, 512 px longest side, temperature 0.1, fixed seed.

Usage (from the repository root):
    python scripts/caption_pool.py \
        --ids logs/mrag_pilot.jsonl logs/mrag_ids_450.jsonl
"""
import argparse
import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import ollama
from PIL import Image

PROMPT = (
    "Describe this image in 2-3 sentences: main object, its shape/colour/pose, "
    "and any visible text."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/MRAG-Bench/manifest.json")
    ap.add_argument("--ids", nargs="+",
                    default=["logs/mrag_pilot.jsonl", "logs/mrag_ids_450.jsonl"])
    ap.add_argument("--cache", default="logs/mrag_caption_cache.json")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--model", default="qwen3-vl:4b")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    man = json.load(open(args.manifest))
    pool_dir = man["pool_dir"]
    by_id = {q["id"]: q for q in man["questions"]}

    wanted = []
    seen = set()
    for path in args.ids:
        for line in open(path):
            if not line.strip():
                continue
            qid = json.loads(line)["id"]
            q = by_id[qid]
            for h in [q["query"]] + list(q["retrieved"]) + list(q["gt"]):
                if h not in seen:
                    seen.add(h)
                    wanted.append(h)

    cache = {}
    if os.path.exists(args.cache):
        cache = json.load(open(args.cache))
    todo = [h for h in wanted if not str(cache.get(h, "")).strip()]

    print(f"unique images={len(wanted)} cached={len(wanted)-len(todo)} todo={len(todo)}")
    if not todo:
        return

    client = ollama.Client(host=args.host, timeout=300)
    lock = threading.Lock()
    done = [0]

    def load(h):
        raw = open(os.path.join(pool_dir, h + ".bin"), "rb").read()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.thumbnail((512, 512))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return buf.getvalue()

    def work(h):
        try:
            r = client.chat(
                model=args.model,
                messages=[{"role": "user", "content": PROMPT, "images": [load(h)]}],
                think=False,
                options={"temperature": 0.1, "seed": 42,
                         "num_predict": 512, "num_ctx": 16384},
            )
            msg = r["message"] if isinstance(r, dict) else r.message
            text = (msg.get("content") if isinstance(msg, dict) else msg.content) or ""
            if not text.strip():
                thinking = (msg.get("thinking") if isinstance(msg, dict)
                            else getattr(msg, "thinking", "")) or ""
                text = thinking.replace("<think>", "").replace("</think>", "").strip()
            text = text.strip()
        except Exception as exc:  # keep a placeholder so reruns retry this image
            text = ""
            print(f"[warn] {h}: {exc}", flush=True)

        with lock:
            if text:
                cache[h] = text
            done[0] += 1
            if done[0] % 25 == 0:
                json.dump(cache, open(args.cache, "w"))
                print(f"captioned {done[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))

    json.dump(cache, open(args.cache, "w"))
    print(f"done; cache entries={len(cache)}")


if __name__ == "__main__":
    main()
