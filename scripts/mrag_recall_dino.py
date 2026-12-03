"""Image-retrieval recall on MRAG-Bench with DINOv2 (instance-level features)."""
import argparse, glob, io, json, os
import numpy as np
import torch
from PIL import Image

MAN = "data/MRAG-Bench/manifest.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=MAN)
    ap.add_argument("--cache", default="logs/mrag_dino_emb.npz")
    ap.add_argument("--model", default="dinov2_vits14")
    ap.add_argument("--ks", default="1,5,10")
    args = ap.parse_args()

    man = json.load(open(args.manifest))
    paths = sorted(glob.glob(os.path.join(man["pool_dir"], "*.bin")))
    ks = [int(x) for x in args.ks.split(",")]

    if os.path.exists(args.cache):
        z = np.load(args.cache, allow_pickle=True)
        emb, order = z["emb"], list(z["order"])
        print("loaded cache", emb.shape)
    else:
        model = torch.hub.load("facebookresearch/dinov2", args.model)
        model.eval().cuda()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
        embs, order = [], []
        with torch.no_grad():
            for i, p in enumerate(paths):
                img = Image.open(io.BytesIO(open(p, "rb").read())).convert("RGB").resize((224, 224))
                x = torch.from_numpy(np.asarray(img)).float().permute(2, 0, 1).unsqueeze(0).cuda() / 255.0
                x = (x - mean) / std
                v = model(x).float().cpu().numpy()[0]
                v /= (np.linalg.norm(v) + 1e-8)
                embs.append(v); order.append(os.path.basename(p).split(".")[0])
                if (i + 1) % 500 == 0:
                    print(f"embedded {i+1}/{len(paths)}", flush=True)
        emb = np.stack(embs)
        np.savez(args.cache, emb=emb, order=np.array(order))
        print("saved", emb.shape)

    idx = {h: i for i, h in enumerate(order)}
    qs = [q for q in man["questions"] if q["query"] in idx and any(g in idx for g in q["gt"])]
    rec = {k: [] for k in ks}; per = {}
    ret_hit = []
    for q in qs:
        qi = idx[q["query"]]
        sims = emb @ emb[qi]; sims[qi] = -1
        rank = np.argsort(-sims)
        gts = {idx[g] for g in q["gt"] if g in idx}
        for k in ks:
            hit = len(gts & set(rank[:k])) > 0
            rec[k].append(hit)
            per.setdefault(q["scenario"], {k: [] for k in ks})[k].append(hit)
        ret_hit.append(len(gts & {idx[r] for r in q["retrieved"] if r in idx}) > 0)

    print(f"\nquestions {len(qs)} pool {len(order)}")
    for k in ks:
        print(f"DINOv2 recall@{k}: {np.mean(rec[k]):.4f}")
    print(f"provided hit-rate: {np.mean(ret_hit):.4f}")
    print("\nper scenario:")
    for s, d in sorted(per.items()):
        prov = [ret_hit[i] for i, q in enumerate(qs) if q["scenario"] == s]
        print(f"  {s:14} n={len(d[5]):3} r@5={np.mean(d[5]):.3f} provided={np.mean(prov):.3f}")


if __name__ == "__main__":
    main()
