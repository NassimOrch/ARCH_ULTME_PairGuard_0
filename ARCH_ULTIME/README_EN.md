# ARCH_ULTIME — complete-graph research release

**Release identifier:** `ARCH_ULTIME_COMPLETE_RESEARCH_V1`  
**Model checkpoint:** `artifacts/checkpoints/ARCH_ULTIME_complete_final_inference.pt`  
**Training checkpoint:** `artifacts/checkpoints/ARCH_ULTIME_complete_final_training.pt`  
**Author designation supplied by project owner:** Bensalem Nassim.

## What ARCH_ULTIME is

ARCH_ULTIME is a compact, byte-level autoregressive research model and runtime architecture. This release contains the current executable implementation of the mechanisms mapped in the supplied ARCH theory set: adaptive attention gating, hierarchical subspace selection, TSN-controlled beam routing, multi-path attention, shared/per-layer KV caching, NUCLEUS-6 software supervision, HME/SHMEF operators, PQ/HNSW retrieval structures, and a VPU software resource planner.

The package contains runnable Python source, configs, test suite, training and evaluation scripts, selected model weights, a bilingual formalization and source register, and SHA-256 manifests. Original theory/source documents and their raw extracted text are not included.

## Mechanism map

- **Dynamic Key Gating:** learned sigmoid gating and validation-calibrated per-layer thresholds.
- **HLCTC_s Subspace Pruning:** selected active dimensions are used by full and incremental paths; purge is enforced.
- **TSN-Core Beam-Gating:** runtime risk controls beam width/route and security fallback.
- **Multi-Path Attention:** local, shared, prefix and decay paths are mixed in the attention result.
- **KV reuse:** shared K/V projection is performed before the layer loop; layer KV state is cached for incremental decoding with a bounded context and position rebasing.
- **NUCLEUS-6:** six software roles (TSN-Core, Mobile Sandbox, Phase-0, COF, ADN_emb_com auditor, immunity policy/HLCTC); signed state/evidence, Ed25519 checks, anti-replay, hash-chain integrity, COF lifecycle, key rotation and persistence.
- **HME/SHMEF:** hierarchical active groups with dot-product, correlation, semantic AND/OR, dimensional projection and contextual update over DperD dimensions.
- **PQ/HNSW:** product-quantized codes and an in-process hierarchical graph shortlist followed by candidate reranking.
- **VPU:** software resource planning for active-key, path and thread budgets.

These are software research implementations. The VPU is not a physical accelerator. NUCLEUS-6 is not an independently certified security boundary, HSM, TEE or OS sandbox. The HNSW index is a small in-process research index, not a production vector database. See `docs/FINAL_IMPLEMENTATION_STATUS_EN.md` and `docs/ETAT_FINAL_IMPLEMENTATION_FR.md` for implementation boundaries and evidence.

## Installation

Python 3.10 or newer is required. From the package root:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

The tested environment used Python 3.13 and CPU PyTorch. A compatible PyTorch build may be needed for other platforms.

## Run inference

The default script loads the final inference checkpoint:

```bash
python scripts/run_inference.py \
  --prompt "Explain the ARCH_ULTIME architecture." \
  --max-new-tokens 120 \
  --temperature 0.8 \
  --top-p 0.9
```

To select a different checkpoint, provide `--checkpoint CHECKPOINT_FILENAME`. The inference wrapper calls local NUCLEUS authorization and writes a hash-chained local audit entry. Keep the audit file private; do not include secrets or personal data in prompts.

This is a small research language model, not a general-purpose assistant. Output quality may be fragmented and is not certified by the byte-level loss metric.

## Run tests and verify files

```bash
python verify_package.py
PYTHONPATH=src python -m pytest -q -p no:cacheprovider tests
```

At handoff, the current package test suite reported **57 passed**. The separate packages reported 18 PairGuard tests and 20 ACCE tests. Unit/integration tests establish only the tested software invariants; they are not proof of theoretical completeness, generalization or security certification.

## Training and data

The final model was **warm-start fine-tuned for 1,000 cumulative updates** after adding the final HME trainable parameters. This was not pretraining from random initialization. The best tracked validation-subset byte cross-entropy was 2.293501214834111 on a 16-row subset (7,073 valid bytes/tokens) at update 1,000. Do not interpret this as a full validation or test score.

The raw training/validation/test JSONL text is intentionally omitted because it contains excerpts from the owner's private source documents. `data/derived_corpus/corpus_manifest.json` records source hashes, split method and row counts. `scripts/build_corpus.py` can rebuild the derived corpus from the owner's own private source files. Review its CLI with:

```bash
python scripts/build_corpus.py --help
```

A complete final held-out evaluation of the exact final checkpoint did **not** finish in the creation environment. The earlier `reports/completed_full_evaluation_final.json` is a historical evaluation of checkpoint v3, before the final HME fine-tuning run; it is not a benchmark of the final checkpoint. No final test CE, end-to-end latency or final comparison with the Transformer is claimed for the final checkpoint. The precise stopping point and a reproducible command are in `docs/FINAL_IMPLEMENTATION_STATUS_EN.md`.

## Package contents

- `src/arch_ultime/`: model, adaptive attention, shared/per-layer cache, HME, PQ/HNSW, NUCLEUS security, VPU, orchestration and tokenizer.
- `scripts/`: inference, corpus build, training, calibration and evaluation.
- `configs/`: model parameters, calibrated runtime thresholds and local security policy.
- `artifacts/checkpoints/`: final inference checkpoint, training-state checkpoint and historical checkpoints.
- `reports/`: training/calibration results and historical evaluations, clearly scoped by the final status report.
- `docs/`: bilingual formalization, traceability, source reference register, tests, incident report and final implementation status.
- `data/`: source/corpus manifests only; raw JSONL text is excluded.
- `SHA256SUMS.txt`: package file manifest.

## License and release policy

See `LICENSE.txt` and `LICENSE_FR.txt`. The requested custom terms are preserved: a no-fee permission may be considered only while the enterprise's aggregate revenue across all revenue streams does not exceed USD 1,000,000; **every commercial use still requires a prior written agreement signed by Bensalem Nassim**. The threshold does not automatically grant commercial rights. This is a custom, non-OSI license template and should be reviewed by qualified counsel.

The complete official model and any public release will appear in Releases only when the author chooses to publish it. No public publication or external upload was performed for this handoff.
