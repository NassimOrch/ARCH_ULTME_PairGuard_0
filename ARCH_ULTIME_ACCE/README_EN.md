# ARCH_ULTIME_ACCE — experimental ACCE-C-EMB adaptation

**Package version:** 0.1.0-research  
**Status:** optional experimental branch; not the default model.  
**Parent:** ARCH_ULTIME four-view research reconstruction.  
**Author designated by the project owner:** Bensalem Nassim.

## What this package contains

This package adds an experimental ACCE-C-style attention path to the four-view ARCH_ULTIME model. The selected variant uses the EMB view as its base, and three causal low-rank correction branches from the remaining CHAR, ST and HME views. It retains the original four-view tokenizer and byte vocabulary.

This is **not** a byte-identical integration of the five-view ACCE model found in the supplied ARCH 1.0 release. In particular, ARCH_ULTIME has no independent META view, so the original five-view ACCE design cannot be claimed as fully ported. The adapter is deliberately labeled ACCE-C-EMB.

## Matched evaluation (authoritative 200-repeat report)

Protocol: same 109-row validation and 126-row test split, UTF-8 byte-level cross-entropy, context 96, batch 1, CPU, one PyTorch thread, 5 warmups and 200 forward-latency measurements.

| Model | Test CE / byte | Median forward latency |
|---|---:|---:|
| ARCH_ULTIME baseline (SFT v1) | 2.398944 | 7.9995 ms |
| ARCH_ULTIME + ACCE-C-EMB | 2.414107 | 11.8724 ms |
| Compact Transformer baseline (SFT v1) | 2.758832 | 0.5122 ms |

ACCE-C-EMB is worse than its ARCH baseline on test CE by about 0.63% and is 48.4% slower in median forward latency. The Transformer is much faster under this CPU protocol but has higher test byte CE. The measurements exclude tokenization and autoregressive generation time and are not a human-rated quality test.

**Decision:** do not enable ACCE-C-EMB by default. Keep it as a reproducible research branch for ablation and further training only.

## Implementation outline

- The model remains four-view CHAR/ST/EMB/HME.
- ACCE uses 4 attention heads (head dimension 12), rank-8 causal linear correction branches and LoRA on Q/K/V/output projections.
- EMB is the base view by default. The selected base path uses causal dense attention with a causal mask.
- The three non-base views provide prefix-linear correction fields. HLCTC scales the correction budget by confidence route: full at route 0, half at route 1, disabled at route 2.
- Corde/Super-Cord dissimilarity affects base attention scores.
- CRC remains a causal prefix aggregate.
- The uncertainty scalar is computed by correction branches but is not currently used as a downstream decision signal; it must not be described as a complete uncertainty-governed fallback.
- The ACCE path is dense in time for base attention and computes pairwise cord dissimilarity; no claim of sublinear attention cost is made.

## Install and run

Python 3.10+ and PyTorch are required:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install pytest
```

Run a local prompt:

```bash
python scripts/run_acce_inference.py \
  --prompt "Describe the causal ACCE branch." \
  --checkpoint ARCH_ULTIME_ACCE_C_EMB_120steps_seq96.pt \
  --max-new-tokens 120
```

The default selected checkpoint is:

`artifacts/checkpoints/ARCH_ULTIME_ACCE_C_EMB_120steps_seq96.pt`

The output may be incoherent; the parent ARCH project did not pass its conversational-quality gate.

## Tests

```bash
PYTHONPATH=src python -m pytest -q tests
```

The tests include the parent ARCH unit suite plus ACCE forward/backward and strict checkpoint-loading checks. Passing tests do not demonstrate language quality or a performance gain.

## Re-training ACCE on an authorized corpus

The raw project-derived corpus is intentionally omitted. Supply external `train.jsonl` and `validation.jsonl` files with one `{"text": "..."}` record per line:

```bash
python scripts/train_acce.py \
  --data-root /absolute/path/to/authorized_dataset \
  --init-checkpoint artifacts/checkpoints/ARCH_ULTIME_baseline_sft_v1_replay.pt \
  --steps 120 \
  --batch-size 2 \
  --seq-len 96 \
  --out artifacts/checkpoints/my_acce_experiment.pt
```

This command adapts only ACCE attention parameters while transferring shape-compatible parent weights. It does not recreate the original five-view ARCH 1.0 model.

## Source policy, privacy and Releases

The original ARCH 1.0/2.0 theory documents and the source-derived corpus are not included. `docs/SOURCE_REFERENCES_EN_FR.md` names the source materials and summarizes their topics. The complete production-scale model and any future official full package will appear only in the author's official **Releases**, when the author decides to publish. Do not mirror or redistribute this private research package.

## License

See `LICENSE.txt` and `LICENSE_FR.txt`. Any commercial use requires a prior written agreement signed by Bensalem Nassim. A no-fee agreement may be considered only while aggregate company revenue across all streams does not exceed USD 1,000,000. Downloading this package does not grant commercial rights.

## Reproduce the matched evaluation

Prepare a private data directory containing `validation.jsonl` and `test.jsonl`, one JSON object with a UTF-8 `text` field per line. Use the same data split for all three models. The original source-derived corpus is deliberately not distributed.

```bash
python scripts/evaluate_models.py \
  --data-root /absolute/path/to/private_corpus \
  --seq-len 96 \
  --latency-repeats 200 \
  --out reports/matched_evaluation.json
```

The default checkpoints are the ARCH_ULTIME SFT v1 baseline, the 120-update ACCE-C-EMB sequence-96 experiment, and the Transformer SFT v1 baseline. The report measures byte-level next-token CE and forward-only latency; it does not rate generated answers or measure end-to-end generation.
