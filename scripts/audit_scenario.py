"""Recompute per-scenario accuracies and Wilson intervals (Tables 7/8)."""
import json, math
from collections import defaultdict

OUT = "logs/audit_scenario.txt"
rows = [json.loads(l) for l in open("logs/mrag_vlm_core.jsonl")]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


by = defaultdict(list)
for r in rows:
    by[r["scenario"]].append(r)

L = []
for s in sorted(by):
    v = by[s]; n = len(v); line = [f"{s} n={n}"]
    for arm in ("closed", "provided", "gt"):
        k = sum(bool(r[f"{arm}_ok"]) for r in v)
        lo, hi = wilson(k, n)
        line.append(f"{arm}={k/n:.4f} [{lo:.4f},{hi:.4f}]")
    L.append("  ".join(line))
for arm in ("closed", "provided", "gt"):
    k = sum(bool(r[f"{arm}_ok"]) for r in rows)
    L.append(f"ALL {arm}={k/len(rows):.4f}")

txt = "\n".join(L)
open(OUT, "w").write(txt + "\n")
print(txt)
