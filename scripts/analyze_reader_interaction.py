"""Reader x evidence interaction: Qwen3-VL-4B vs InternVL3-8B."""
import json
import numpy as np

q = {str(r["id"]): r for r in (json.loads(l) for l in open("logs/mrag_vlm_core.jsonl"))}
qr = {str(r["id"]): r for r in (json.loads(l) for l in open("logs/mrag_vlm_random.jsonl"))}
i = {str(r["id"]): r for r in (json.loads(l) for l in open("logs/mrag_vlm_reader2.jsonl"))}
ids = [k for k in q if k in i]


def vec(r, a):
    return int(bool(r[f"{a}_ok"]))


d_ret_q = np.array([vec(q[k], "provided") - vec(q[k], "closed") for k in ids], float)
d_ret_i = np.array([vec(i[k], "provided") - vec(i[k], "closed") for k in ids], float)
d_rel_q = np.array([vec(q[k], "provided") - vec(qr[k], "random") for k in ids], float)
d_rel_i = np.array([vec(i[k], "provided") - vec(i[k], "random") for k in ids], float)

rng = np.random.default_rng(1)


def boot(x, reps=10000):
    return np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(reps)], [2.5, 97.5])


lines=[f"n={len(ids)}"]
for name, a, b in (("retrieval (prov-closed)", d_ret_q, d_ret_i),
                   ("relevance (prov-random)", d_rel_q, d_rel_i)):
    lo1, hi1 = boot(a)
    lo2, hi2 = boot(b)
    diff = a - b
    lo3, hi3 = boot(diff)
    lines.append(f"{name}: qwen={a.mean():+.4f} [{lo1:+.4f},{hi1:+.4f}] "
                 f"internvl={b.mean():+.4f} [{lo2:+.4f},{hi2:+.4f}] "
                 f"interaction={diff.mean():+.4f} [{lo3:+.4f},{hi3:+.4f}]")

txt="\n".join(lines)
open("logs/reader_interaction.txt","w").write(txt+"\n")
print(txt)
