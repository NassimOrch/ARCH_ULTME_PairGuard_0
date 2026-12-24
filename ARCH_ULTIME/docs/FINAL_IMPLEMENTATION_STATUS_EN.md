# ARCH_ULTIME — final implementation and release status

**Release:** `ARCH_ULTIME_COMPLETE_RESEARCH_V1`  
**Checkpoint selected:** global update 1,000 (warm-start fine-tuning after HME additions)  
**Status:** code, checkpoint, validation-only calibration, tests, and package integrity verified. The final held-out benchmark for this exact checkpoint is **not complete**.  
**Owner/author designation supplied by the project owner:** Bensalem Nassim.

## 1. Implemented mechanisms and runtime path

| Mechanism | Implementation in this package | Evidence / boundary |
|---|---|---|
| Dynamic Key Gating | Learned sigmoid gate is evaluated per query/key position and applied before K/V projection/attention candidate use. Thresholds are calibrated on validation only. | `src/arch_ultime/attention.py`, `adaptive.py`; `reports/router_calibration_final.json`; tests in `test_full_mechanisms.py`. The measured raw keep fraction during calibration was about 70% per layer. |
| HLCTC_s / Subspace Pruning | Active feature groups are selected and the attention/representation path is restricted to those dimensions. Purge is enforced in both full-forward and incremental paths. | `adaptive.py`, `attention.py`; regression tests cover full forward, incremental inference, and purge. The tested configuration activated 50% of feature dimensions. |
| TSN-Core dynamic beam gating | Runtime risk/criticality controls beam width and route selection; security fallback remains available when alarms or ambiguity require it. | `adaptive.py`, `attention.py`; per-layer beam/fallback diagnostics; validation calibration. |
| Multi-path attention routing | Four paths are represented and mixed: local, shared, prefix, and decay paths. Their weights are computed and contribute to the attention output. | `attention.py`; test coverage and per-path runtime metrics. |
| Shared K/V and incremental cache | Shared K/V projections are prepared before the layer loop; per-layer KV state is retained for incremental generation, bounded by context length and rebased on context overflow. | `model.py`, `cache.py`, `attention.py`; full-vs-incremental equivalence and overflow/rebase tests. This is a software cache, not a distributed or cross-process cache. |
| NUCLEUS-6 supervision | Six software roles are invoked: TSN-Core, Mobile Sandbox, Phase-0, COF, ADN_emb_com auditor, and immunity policy/HLCTC. The package includes signed observations/policy state, Ed25519 verification, anti-replay sequencing/nonces, hash-chain integrity, COF lifecycle state, key rotation and persistence tests. | `nucleus_security.py`, `adaptive.py`; `test_nucleus_security.py`; current full suite. This is a local software security control plane, not an independently certified production security boundary, HSM, trusted execution environment, or OS sandbox. |
| HME / SHMEF | Hierarchical expert/dimension groups and per-token selection are used to restrict active blocks; operator interactions include dot-product, correlation, semantic AND/OR, dimensional projection, and contextual update over active DperD dimensions. | `hme.py`; `test_full_mechanisms.py`; runtime metrics. |
| PQ / HNSW | Product-quantized representations/codes are generated; an in-process hierarchical proximity graph selects candidates which are reranked within the candidate set, with a controlled exhaustive fallback. | `pq.py`, `hme.py`; tests cover graph navigation, candidate shortlist and fallback. The supplied index is a small research index, not a production vector database. |
| VPU | A software resource planner selects bounded active-key/path/thread budgets based on runtime constraints. | `vpu.py`; load/budget tests and diagnostics. It is **not** a physical VPU accelerator or a hardware kernel implementation. |
| NUCLEUS/ADN supervision of runtime | Runtime alarms cover K/V integrity/drift, activation anomalies, subspace coherence, beam anomalies and memory budget. Alarm/fallback reasons are exposed in metrics. | `nucleus_security.py`, `attention.py`; unit and integration tests. |

These are executable research implementations of the named mechanisms, not a claim that every equation, parameter, hardware assumption, or unstated variant in every supplied theory has been proven identical. The source-to-code traceability documents remain the authority for what was mapped to which source sections.

## 2. Training and selected checkpoint

- Architecture: current full graph with dynamic gating, subspace pruning, TSN beam control, four-path attention, shared/per-layer KV cache, six NUCLEUS roles, HME/SHMEF, PQ/HNSW, and VPU software planning.
- Training method: **warm-start fine-tuning**, not pretraining from random initialization.
- Warm-start origin: `ARCH_ULTIME_complete_v3.pt`; the new HME parameters added after that checkpoint were initialized/trained in the subsequent run.
- Cumulative updates recorded in the final training report: **1,000**.
- Batch size: 4; context length: 96 bytes; CPU; single seed `20261224`.
- Best validation-subset byte cross-entropy: **2.293501214834111** at update 1,000 (16-row subset, 7,073 valid tokens). This is a training-selection metric, not the full validation result.
- The checkpoint selected for inference is `artifacts/checkpoints/ARCH_ULTIME_complete_final_inference.pt`.
- The full optimizer/training state is `artifacts/checkpoints/ARCH_ULTIME_complete_final_training.pt`.
- The calibration report targets `ARCH_ULTIME_complete_v15.pt`; its SHA-256 is checked against the file and matches exactly.
- Validation-only calibration: 109 validation rows, 636 windows, 55,329 valid tokens; target raw key keep fraction 0.70; measured fallback fraction **0.042184** (4.2184%), below the configured 10% ceiling. The report explicitly warns that these are empirical runtime controls, not calibrated probabilities.

## 3. Verification completed in this handoff

- ARCH_ULTIME tests: **57 passed**.
- PairGuard_arch_v_0 tests: **18 passed**.
- ARCH_ULTIME_ACCE tests: **20 passed**.
- Final inference checkpoint: strict `state_dict` load with no missing/unexpected parameters; one forward pass produced finite logits of shape `[1, 24, 259]`; one-token generation returned a token.
- `router_calibration_final.json` checkpoint SHA-256 equals the SHA-256 of `ARCH_ULTIME_complete_v15.pt`.
- Release archives are rebuilt from the final package tree, ZIP CRC-tested, extracted to a clean directory, and SHA-256 verified.

## 4. Exact stopping point — not completed

The following task was attempted but **did not finish**:

**Full held-out evaluation of the final 1,000-update checkpoint** using `scripts/evaluate_complete.py` on the entire validation and test splits, plus forward/generation latency. Several runs with batch sizes 8, 32 and 64 exceeded the interactive execution window before writing `completed_full_evaluation_final_v2.json`. Therefore:

1. No final-checkpoint test cross-entropy is claimed.
2. No final-checkpoint latency or generation-throughput result is claimed.
3. No final-checkpoint comparison against the Transformer is claimed.
4. The existing `completed_full_evaluation_final.json` is a **historical v3 evaluation**, before the final HME-parameter warm-start run. It must not be interpreted as a measurement of the final inference checkpoint.
5. The VPU is software planning only; physical accelerator implementation is not included.
6. Training from scratch, multi-seed replication, external/OOD evaluation, human-rated generation quality and independent security review remain outstanding.

### Reproduce the unfinished final benchmark

From the package root, with the derived corpus regenerated from the owner's private sources (the raw corpus is intentionally not shipped):

```bash
python -m pip install -r requirements.txt
python scripts/build_corpus.py --help
python scripts/evaluate_complete.py \
  --checkpoint ARCH_ULTIME_complete_final_training.pt \
  --data-root /absolute/path/to/owner-regenerated-derived_corpus \
  --batch-size 8 --seq-len 96 \
  --latency-repeats 20 --generation-repeats 3 \
  --out reports/completed_full_evaluation_final.json
```

The actual command-line flags accepted by `build_corpus.py` are shown by `--help`. Use the exact same data-generation settings/split seed documented in `data/derived_corpus/corpus_manifest.json`, and verify the regenerated data hashes before comparing results. If the run is too slow, use smaller batches and run validation and test scoring separately; do not substitute a validation subset for the held-out test.

## 5. Data and source handling

The raw JSONL training/validation/test texts are excluded because they reproduce chunks from the user's private source documents. The package retains corpus manifests, source hashes, split policy, training scripts, checkpoint provenance and the bilingual source register. The original source archives and theory documents are not included.

## 6. License and publication

See `LICENSE.txt` and `LICENSE_FR.txt`. The requested custom terms are preserved: a no-fee permission may be considered only while the enterprise's aggregate revenue across its revenue streams does not exceed USD 1,000,000; **all commercial use still requires a prior written agreement signed by Bensalem Nassim**. The threshold does not automatically grant commercial rights. This is a custom, non-OSI license template, not legal advice.

No public publication or external upload was performed. The complete official model is to be placed in Releases only when the author chooses to publish it.
