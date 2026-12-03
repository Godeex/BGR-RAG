"""Embed MMDocRAG questions and candidate quotes with qwen3-embedding:0.6b."""
import json, time
import numpy as np
import requests

SRC = "logs/mmdocrag_candidates.jsonl"
OUT = "logs/mmdocrag_emb.npz"
HOST = "http://localhost:11434"
MODEL = "qwen3-embedding:0.6b"
BATCH = 48

rows = [json.loads(l) for l in open(SRC)]


def embed(texts):
    for attempt in range(4):
        try:
            r = requests.post(f"{HOST}/api/embed", json={"model": MODEL, "input": texts}, timeout=180)
            r.raise_for_status()
            return r.json()["embeddings"]
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


# dedup by text
uniq = {}
for r in rows:
    for t in (r["question"], r["content"]):
        if t and t.strip() and t not in uniq:
            uniq[t] = None
texts = list(uniq)
print("unique texts", len(texts))
vecs = []
for i in range(0, len(texts), BATCH):
    chunk = texts[i:i + BATCH]
    vecs.extend(embed(chunk))
    if (i // BATCH) % 20 == 0:
        print(f"{i}/{len(texts)}", flush=True)
emb = np.asarray(vecs, dtype=np.float32)
emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
for t, v in zip(texts, emb):
    uniq[t] = v

cand = np.stack([uniq.get(r["content"]) if r["content"].strip() else np.zeros(emb.shape[1], np.float32)
                 for r in rows])
qvec = {}
for r in rows:
    qvec.setdefault(r["qid"], uniq[r["question"]])
qids = list(qvec)
Q = np.stack([qvec[q] for q in qids])
np.savez_compressed(OUT, cand=cand, qids=np.array(qids), Q=Q,
                    qid=np.array([r["qid"] for r in rows]),
                    quote_id=np.array([r["quote_id"] for r in rows]),
                    is_gt=np.array([r["is_gt"] for r in rows]),
                    content=np.array([r["content"] for r in rows]))
print("saved", OUT, cand.shape, Q.shape)
