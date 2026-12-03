# Code for “Beyond Global Relevance: An Empirical Audit of Ranking and Answer Utility in Multimodal Retrieval-Augmented Generation”

This archive contains the experiment code for the paper. It is anonymized for
review: there are no author names, institutions, absolute paths, API keys, or
private data. All scripts use relative paths and a local Ollama endpoint.

The archive contains **code only**. Raw benchmark images, model weights,
embeddings, captions, and run logs are not redistributed here. They can be
regenerated from the public benchmarks and the commands below.

## Contents

```
scripts/                 experiment and analysis code
samples/
  mrag_pilot.jsonl       135-question pilot question IDs (paper development split)
  mrag_ids_450.jsonl     450-question primary sample IDs (50 per scenario)
logs/                    output directory (empty in the archive)
figures/                 figure output directory (empty in the archive)
requirements.txt         core dependencies
requirements-reader2.txt optional Reader-2 dependencies
```

The two ID files are experimental metadata, not model outputs. `mrag_ids_450.jsonl`
is reproduced exactly by `scripts/make_sample.py` (seed 7); `mrag_pilot.jsonl`
is the fixed pilot list used to define the development split and the 52-question
pilot overlap.

### Scorer names used in the code

The scripts retain the internal scorer labels used during the run:

| Paper name | Code name |
| --- | --- |
| Sim (DINOv2) | `B0`, `sim` |
| LLM (generic) | `B1`, `generic` |
| LLM+Opt (matched) | `B1+Opt`, `b1_options` |
| Decomp (E/S/A+R) | `B5`, `B5` factors `E`/`S`/`A`/`R` |

`logs/audit_b5_ablation.txt` is the Decomp calibration ablation (remove `R` and
refit on `E/S/A`).

In the L3 reader logs the arms are `closed` (query image only), `provided`
(the five benchmark candidates, i.e. retrieved), `gt` (ground-truth images only,
i.e. oracle), and `random` (matched donor images). `mrag_vlm_core.py` also
writes exploratory `dino3`/`dino5` arms; they are not used in the paper.

## Data layout

Place the public benchmarks under `data/` before running:

```
data/MRAG-Bench/
  test-*.parquet          # official MRAG-Bench parquet files
  pool/                   # created by scripts/mrag_pool.py
  manifest.json           # created by scripts/mrag_pool.py

data/MMDocRAG/
  dev_20.jsonl            # official MMDocRAG dev split
  evaluation_20.jsonl     # official MMDocRAG test split
```

`mrag_pool.py` reads the official parquet columns (`id`, `scenario`,
`image_type`, `question`, `A`–`D`, `answer_choice`, `image`, `gt_images`,
`retrieved_images`), exports every image to `pool/<sha1>.bin`, and writes a
question manifest with content hashes. The provided five-candidate pool is kept
fixed; no candidate from another question is added.

MMDocRAG is used only for the quote-level L1/L2 external audit. Its JSONL
records are expected to contain `q_id`, `doc_name`, `domain`, `question`,
`gold_quotes`, `text_quotes`, and `img_quotes`; each quote has `quote_id`,
`type`, and either `text` or `img_description`.

If you use different paths, edit the module-level constants at the top of each
script or pass the corresponding command-line argument where available.

## Environment

Python 3.10+ and a local Ollama server:

```bash
pip install -r requirements.txt

ollama pull qwen3-vl:4b          # captioning and Reader-1
ollama pull qwen2.5:14b          # text scorer
ollama pull qwen3-embedding:0.6b # MMDocRAG embedding baseline
```

Reader-2 (InternVL3-8B-Instruct) additionally needs a GPU and:

```bash
pip install -r requirements-reader2.txt
# place the model at models/InternVL3-8B-Instruct, or pass --model
```

DINOv2 ViT-S/14 is loaded through `torch.hub` by `mrag_recall_dino.py` and
needs a GPU. All reported generations use temperature 0.1 and fixed seeds.

## Reproduction

Run every command from the archive root. Create the output directories and copy
the fixed ID lists first:

```bash
mkdir -p logs figures
cp samples/mrag_pilot.jsonl logs/
cp samples/mrag_ids_450.jsonl logs/
```

### 1. Pool, sample, captions, image features

```bash
python scripts/mrag_pool.py
python scripts/make_sample.py                 # writes logs/mrag_ids_450.jsonl
python scripts/caption_pool.py                # writes logs/mrag_caption_cache.json
python scripts/mrag_recall_dino.py            # writes logs/mrag_dino_emb.npz
```

### 2. Development split and Decomp fitting data

The 45-question development split and the frozen Decomp coefficients are built
from the 135-question pilot:

```bash
python scripts/rcmr_p0_build.py               # logs/rcmr_p0_candidates.jsonl
python scripts/rcmr_p0_score_text.py          # logs/rcmr_p0_scores.jsonl
```

### 3. L1/L2 scores on the 398 primary questions

```bash
python scripts/rcmr_l2_build.py               # 2,250-candidate table
python scripts/rcmr_l2_score_text.py          # generic LLM, E/S/A factors
python scripts/rcmr_llm_options.py            # information-matched LLM+Opt
```

### 4. L1/L2 analyses

```bash
python scripts/rcmr_l2_analyze.py             # pooled AUROC, mean AUCq, P@1/P@3/nDCG
python scripts/audit_final_stats.py           # paired differences and bootstrap CIs
python scripts/audit_repro_check.py           # independent recomputation checks
python scripts/audit_decomp_212.py            # pair decomposition, 398 vs 212
python scripts/audit_holm.py                  # Holm families
python scripts/audit_k0_k5.py                 # k=0 / k=5 removal
python scripts/audit_removal_ci.py            # subset removal intervals
python scripts/audit_normalization.py         # per-query normalization
python scripts/audit_composition.py           # query-composition reweighting
python scripts/audit_pool_sensitivity.py      # 3/4-candidate subsampling
python scripts/audit_dedup.py                 # repeated-image deduplication
python scripts/audit_score_strata.py          # score distributions by stratum
python scripts/audit_calibration_ablation.py  # remove R and refit
python scripts/audit_llm_options.py           # Decomp vs LLM+Opt
```

### 5. L3 answer utility

```bash
python scripts/mrag_vlm_core.py --pilot logs/mrag_ids_450.jsonl
python scripts/mrag_vlm_random.py
python scripts/mrag_vlm_reader2.py

python scripts/audit_l3_paired.py
python scripts/audit_reader_outputs.py
python scripts/audit_random_donors.py
python scripts/audit_scenario.py
python scripts/analyze_reader_interaction.py
```

`mrag_vlm_core.py` produces the closed-book, provided, and oracle arms;
`mrag_vlm_random.py` produces the matched random-donor arm; `mrag_vlm_reader2.py`
replicates all four arms with InternVL3-8B.

### 6. MMDocRAG external audit

```bash
python scripts/mmdocrag_prepare.py
python scripts/mmdocrag_embed.py
python scripts/mmdocrag_b1.py
python scripts/mmdocrag_analyze.py
python scripts/mmdocrag_subset_audit.py
python scripts/mmdocrag_compare.py
```

### 7. Figures

```bash
python scripts/make_paper_figs.py             # Figures 1, 3, 5, 6
python scripts/make_audit_figs.py             # Figure 2
python scripts/make_strata_fig.py             # Figure 4
```

## Table and figure to code map

| Paper item | Script(s) |
| --- | --- |
| Table 3 (candidate and ranking metrics) | `rcmr_l2_analyze.py`, `audit_final_stats.py` |
| Table 4 (paired differences) | `audit_final_stats.py`, `audit_repro_check.py` |
| Table 5 (multiplicity) | `audit_holm.py` |
| Table 6 (pair decomposition) | `audit_decomp_212.py` |
| Table 7 (subset removal) | `audit_removal_ci.py`, `audit_k0_k5.py` |
| Table 8 (normalization) | `audit_normalization.py` |
| Table 9 (answer utility) | `audit_l3_paired.py` |
| Tables 10–11 (scenario) | `audit_scenario.py` |
| Figure 1 (pooled vs within) | `make_paper_figs.py` |
| Figure 2 (per-question changes) | `make_audit_figs.py` |
| Figure 3 (pair decomposition) | `make_paper_figs.py`, `audit_decomp_212.py` |
| Figure 4 (score strata) | `make_strata_fig.py`, `audit_score_strata.py` |
| Figure 5 (normalization) | `make_paper_figs.py`, `audit_normalization.py` |
| Figure 6 (answer transitions) | `make_paper_figs.py`, `audit_l3_paired.py` |
| MMDocRAG L1/L2 audit | `mmdocrag_*.py` |

## Notes on reproducibility

- **Frozen scores.** The Decomp coefficients are fitted on the 45-question
  development split and frozen before the 398-question evaluation. Analysis
  scripts import the shared fitting code from `rcmr_l2_analyze.py`; run them
  from the archive root so `scripts/rcmr_l2_analyze.py` resolves.
- **Clustered inference.** All confidence intervals resample questions, not
  candidates (2,000 draws, seed 2026). The paired P@1 test is exact McNemar.
- **Fixed candidate pool.** The paper never adds candidates from other
  questions. The random L3 arm draws donor images from other questions under
  the documented exclusion constraints, and `audit_random_donors.py` checks
  those constraints.
- **Eligible sets.** Pooled AUROC uses all labelled pairs; mean within-query
  AUROC uses only questions with \(1 \le k \le 4\) positives. The 212-question
  eligible set is a consequence of the fixed pool, not a post-hoc filter.
- **Determinism.** Reported generations use temperature 0.1 and fixed seeds.
  Small floating-point differences across GPU/driver versions are possible.

## Scope

This code supports the audit in the paper: four scorers, two readers, three
evaluation levels, one external quote-level replication. It is not a new RAG
system or reranker, and it contains no private benchmark data.
