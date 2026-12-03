"""P0-R1: matched random-evidence donor audit."""
import json, os, io
from collections import Counter
from PIL import Image

OUT = "logs/audit_random_donors.txt"
man = json.load(open("data/MRAG-Bench/manifest.json"))
by = {q["id"]: q for q in man["questions"]}
pool = man["pool_dir"]
rows = {str(r["id"]): r for r in (json.loads(l) for l in open("logs/mrag_vlm_random.jsonl"))}
missing = []
bad_forbidden = []
bad_option = []
bad_count = []
bad_image = []
donor_use = Counter()
for qid, r in rows.items():
    q = by[int(qid)]
    don = r.get("donors", [])
    if len(don) != 5 or r.get("n_images") != 6:
        bad_count.append((qid, len(don), r.get("n_images")))
    forbidden = {q["query"]} | set(q["retrieved"]) | set(q["gt"])
    target_opts = set(q["options"].values())
    for h in don:
        donor_use[h] += 1
        if h in forbidden:
            bad_forbidden.append((qid, h))
        # every question using this donor must have disjoint options
        for q2 in man["questions"]:
            if h in set(q2["retrieved"]) | set(q2["gt"]):
                if target_opts & set(q2["options"].values()):
                    bad_option.append((qid, h, q2["id"]))
        p = os.path.join(pool, h + ".bin")
        if not os.path.exists(p):
            missing.append((qid, h)); continue
        try:
            im = Image.open(io.BytesIO(open(p, "rb").read()))
            if im.width > 512 or im.height > 512:
                bad_image.append((h, im.size))
        except Exception as e:
            bad_image.append((h, str(e)))

L = [f"targets={len(rows)}", f"donor rows with wrong count: {len(bad_count)}",
     f"donors from target's own query/retrieved/GT: {len(bad_forbidden)}",
     f"option-overlap violations: {len(bad_option)}",
     f"missing donor files: {len(missing)}",
     f"images above 512px: {len(bad_image)}",
     f"unique donors={len(donor_use)}; reused donors={sum(1 for v in donor_use.values() if v>1)}",
     f"max donor reuse={max(donor_use.values()) if donor_use else 0}"]
txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
