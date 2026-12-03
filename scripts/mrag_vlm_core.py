"""MRAG-Bench: native-image path with DINOv2-retrieved images.

Arms: closed (query image), dino3, dino5 (DINOv2 top-k), gt (oracle).
Same 135 questions as the other pilots for paired comparisons.
"""
import argparse, json, os, re
from concurrent.futures import ThreadPoolExecutor
import threading
import numpy as np
import ollama

MAN = "data/MRAG-Bench/manifest.json"


def parse_letter(text):
    m = re.findall(r"(?i)(?:answer|final answer|choice)\s*(?:is|:)?\s*\(?([A-D])\)?", text)
    if m: return m[-1].upper()
    ls = re.findall(r"\b([A-D])\b", text.upper())
    return ls[-1] if ls else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=MAN)
    ap.add_argument("--pilot", default="logs/mrag_pilot.jsonl")
    ap.add_argument("--emb", default="logs/mrag_dino_emb.npz")
    ap.add_argument("--ollama_host", default="http://localhost:11434")
    ap.add_argument("--vlm", default="qwen3-vl:4b")
    ap.add_argument("--out", default="logs/mrag_vlm_core.jsonl")
    args = ap.parse_args()

    man = json.load(open(args.manifest)); pool = man["pool_dir"]
    by_id = {q["id"]: q for q in man["questions"]}
    ids = [json.loads(l)["id"] for l in open(args.pilot) if l.strip()]
    z = np.load(args.emb, allow_pickle=True); emb, order = z["emb"], list(z["order"])
    idx = {h: i for i, h in enumerate(order)}

    from PIL import Image
    import io

    def load(h):
        b = open(os.path.join(pool, h + ".bin"), "rb").read()
        im = Image.open(io.BytesIO(b)).convert("RGB")
        im.thumbnail((512, 512))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
        return buf.getvalue()

    def topk(qid, k):
        q = by_id[qid]; qi = idx[q["query"]]
        sims = emb @ emb[qi]; sims[qi] = -1
        return [order[i] for i in np.argsort(-sims)[:k]]

    client = ollama.Client(host=args.ollama_host)
    stats = {a: [0, 0] for a in ("closed", "provided", "dino3", "dino5", "gt")}
    lock = threading.Lock(); done = [0]
    out = open(args.out, "w", encoding="utf-8")

    def run(qid):
        q = by_id[qid]; o = q["options"]
        base = (f"Question: {q['question']}\nChoices:\nA: {o['A']}\nB: {o['B']}\nC: {o['C']}\nD: {o['D']}\n")
        qi = load(q["query"])
        arms = {
            "closed": [qi],
            "provided": [qi] + [load(h) for h in q["retrieved"][:5]],
            "dino3": [qi] + [load(h) for h in topk(qid, 3)],
            "dino5": [qi] + [load(h) for h in topk(qid, 5)],
            "gt": [qi] + [load(h) for h in q["gt"][:5]],
        }
        row = {"id": qid, "gold": q["answer_choice"], "scenario": q["scenario"]}
        for arm, imgs in arms.items():
            instr = ("Answer with the option's letter from the given choices directly. End with a line: Answer: X"
                     if arm != "closed" else
                     "Answer with the option's letter from the given choices directly. End with a line: Answer: X")
            try:
                r = client.chat(model=args.vlm, messages=[{"role": "user", "content": instr + "\n" + base,
                                                           "images": imgs}], think=False,
                                 options={"temperature": 0.1, "seed": 42, "num_predict": 768, "num_ctx": 16384})
                msg = r["message"] if isinstance(r, dict) else r.message
                text = (msg.get("content") if isinstance(msg, dict) else msg.content) or ""
                if not text.strip():
                    th = (msg.get("thinking") if isinstance(msg, dict) else getattr(msg, "thinking", "")) or ""
                    text = th.replace("<think>", "").replace("</think>", "").strip()
            except Exception as e:
                text = f"ERROR {e}"
            pred = parse_letter(text)
            ok = pred == q["answer_choice"]
            row[arm] = pred; row[f"{arm}_ok"] = ok
            with lock:
                stats[arm][0] += ok; stats[arm][1] += 1
        with lock:
            out.write(json.dumps(row) + "\n"); out.flush(); done[0] += 1
            if done[0] % 10 == 0:
                print(f"[{done[0]}/{len(ids)}] " + " ".join(f"{a}:{v[0]}/{v[1]}" for a, v in stats.items()), flush=True)

    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run, ids))
    print("\n" + " ".join(f"{a}={v[0]}/{v[1]}={v[0]/v[1]:.3f}" for a, v in stats.items()))


if __name__ == "__main__":
    main()
