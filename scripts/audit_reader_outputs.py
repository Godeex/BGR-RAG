"""P0-R2: reader output and parse audit."""
import json

OUT = "logs/audit_reader_outputs.txt"
core = [json.loads(l) for l in open("logs/mrag_vlm_core.jsonl")]
rnd = [json.loads(l) for l in open("logs/mrag_vlm_random.jsonl")]
r2 = [json.loads(l) for l in open("logs/mrag_vlm_reader2.jsonl")]
L = []
for name, rows, arms in (("Qwen3-VL-4B", core, ["closed", "provided", "gt"]),
                         ("Qwen3-VL-4B-random", rnd, ["random"]),
                         ("InternVL3-8B", r2, ["closed", "random", "provided", "gt"])):
    L.append(f"== {name} ==")
    for a in arms:
        vals = [r[a] for r in rows]
        nulls = sum(v is None for v in vals)
        bad = sum(v is not None and v not in "ABCD" for v in vals)
        L.append(f"  {a}: n={len(vals)} null={nulls} ({nulls/len(vals):.1%}) bad={bad}")
txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
