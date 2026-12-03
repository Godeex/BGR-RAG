"""Reader-2 (InternVL3-8B) four-arm L3 replication on the 450 MRAG-Bench questions.

Arms: closed, random (donors from logs/mrag_vlm_random.jsonl), provided, gt.
Same prompt semantics, image budget, and 512px resize as the Qwen3-VL reader.
"""
import argparse, json, os, re
import torch
from PIL import Image
import io
from transformers import AutoTokenizer, AutoModel, AutoImageProcessor

MAN = "data/MRAG-Bench/manifest.json"


def parse_letter(text):
    m = re.findall(r"(?i)(?:answer|final answer|choice)\s*(?:is|:)?\s*\(?([A-D])\)?", text)
    if m:
        return m[-1].upper()
    ls = re.findall(r"\b([A-D])\b", text.upper())
    return ls[-1] if ls else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/InternVL3-8B-Instruct")
    ap.add_argument("--ids", default="logs/mrag_ids_450.jsonl")
    ap.add_argument("--random", default="logs/mrag_vlm_random.jsonl")
    ap.add_argument("--out", default="logs/mrag_vlm_reader2.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    man = json.load(open(MAN))
    pool_dir = man["pool_dir"]
    by_id = {q["id"]: q for q in man["questions"]}
    ids = [json.loads(l)["id"] for l in open(args.ids) if l.strip()]
    if args.limit:
        ids = ids[: args.limit]
    donors = {str(r["id"]): r["donors"] for r in (json.loads(l) for l in open(args.random))}

    def load(h):
        b = open(os.path.join(pool_dir, h + ".bin"), "rb").read()
        im = Image.open(io.BytesIO(b)).convert("RGB")
        im.thumbnail((448, 448))
        return im

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=False)
    processor = AutoImageProcessor.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, dtype=torch.bfloat16,
                                      low_cpu_mem_usage=True, trust_remote_code=True).eval().cuda()
    gen = dict(max_new_tokens=64, do_sample=False)

    out = open(args.out, "w", encoding="utf-8")
    stats = {a: [0, 0] for a in ("closed", "random", "provided", "gt")}
    for n, qid in enumerate(ids, 1):
        q = by_id[qid]
        o = q["options"]
        base = (f"Question: {q['question']}\nChoices:\nA: {o['A']}\nB: {o['B']}\n"
                f"C: {o['C']}\nD: {o['D']}\nAnswer with the option's letter from the given "
                f"choices directly. End with a line: Answer: X")
        qi = load(q["query"])
        arms = {
            "closed": [qi],
            "random": [qi] + [load(h) for h in donors[str(qid)][:5]],
            "provided": [qi] + [load(h) for h in q["retrieved"][:5]],
            "gt": [qi] + [load(h) for h in q["gt"][:5]],
        }
        row = {"id": qid, "gold": q["answer_choice"], "scenario": q["scenario"]}
        for arm, imgs in arms.items():
            try:
                pv = torch.stack([processor(im, return_tensors="pt")["pixel_values"][0]
                                  for im in imgs]).to(torch.bfloat16).cuda()
                qtext = "<image>\n" * len(imgs) + base
                text = model.chat(tokenizer, pv, qtext, gen,
                                  num_patches_list=[1] * len(imgs))
            except Exception as e:
                text = f"ERROR {e}"
            pred = parse_letter(text)
            ok = pred == q["answer_choice"]
            row[arm] = pred
            row[f"{arm}_ok"] = ok
            stats[arm][0] += ok
            stats[arm][1] += 1
        out.write(json.dumps(row) + "\n")
        out.flush()
        if n % 10 == 0:
            print(f"[{n}/{len(ids)}] " + " ".join(f"{a}:{v[0]}/{v[1]}" for a, v in stats.items()),
                  flush=True)
    print(" ".join(f"{a}={v[0]}/{v[1]}={v[0]/max(v[1],1):.3f}" for a, v in stats.items()))


if __name__ == "__main__":
    main()
