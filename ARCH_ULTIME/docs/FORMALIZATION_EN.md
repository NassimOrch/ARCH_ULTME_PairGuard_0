# ARCH_ULTIME — formal architecture, causal dataflow, and source traceability

**Version:** 0.9.0-research  
**Audit basis:** the supplied project package and its ARCH theory bundle; source files are referenced by name in `SOURCE_REFERENCES_EN_FR.md` and are not redistributed here.  
**Status:** partial implementation of a broader proposal; not a proof of complete theoretical fidelity.

## 1. Notation and boundary

Let a batch of byte-token IDs be \(X\in\{0,\ldots,258\}^{B\times T}\), where 0–255 are UTF-8 bytes, 256 is PAD, 257 BOS and 258 EOS. The configured context is \(T\leq96\). The current model is an autoregressive predictor; its trained objective is next-byte cross-entropy. It is not a large pretrained foundation model.

## 2. Input-view construction

For each position \(t\), four streams are built:

- \(C_t=E_C(x_t)\), the byte/character embedding;
- \(S_t=E_S(\operatorname{type}(x_t))\), a six-class structural token type;
- \(E_t=E_E(x_t)\), a separate byte embedding;
- \(H_t=\tfrac12(\operatorname{Conv}_{3}^{causal}(E)_{t}+\operatorname{Conv}_{7}^{causal}(E)_{t})\), the short/long causal HME view.

The causal convolutions use left-only padding. Given a binary or clipped view mask \(m_{t,j}\), the current implementation uses normalized masked averaging:

\[
u_t=\frac{\sum_{j\in\{C,S,E,H\}}m_{t,j}V_{t,j}}
{\max(1,\sum_jm_{t,j})},\quad
h_t^{(0)}=\operatorname{LayerNorm}(u_t+P_t).
\]

This is a four-view implementation. It is not the five-view ACCE input of the separate ARCH 1.0 package; the original ACCE META view is not present.

## 3. ARCH block and attention

For each block \(l\):

\[
z^{(l)}=\operatorname{LN}_1(h^{(l)}),\quad
h'^{(l)}=h^{(l)}+\operatorname{AttentionRevers}(z^{(l)}),
\]
\[
h^{(l+1)}=h'^{(l)}+
W_2^{LoRA}\operatorname{GELU}(W_1^{LoRA}\operatorname{LN}_2(h'^{(l)})).
\]

The configured model has two blocks, \(d=48\), a causal rolling candidate window \(W=24\), \(k=6\), and LoRA rank 2. For one layer:

\[
Q=XW_Q',\quad K=XW_K',\quad V=XW_V',\qquad
W'=W+\frac{\alpha}{r}BA.
\]

Q/K/V are projected once per layer forward and reused by its sparse path and any dense fallback in that same forward. There is no persistent K/V cache across decoding steps and no cross-layer K/V reuse.

### 3.1 CordeDLia-weighted candidate score

A Super-Cord encoder produces position, tension, signature, heat and confidence features. The implementation forms a weighted dissimilarity \(D_{t,s}\) from those four geometric/fingerprint terms and computes:

\[
a_{t,s}=\frac{q_t^\top k_s}{\sqrt d}
-\operatorname{softplus}(\lambda)D_{t,s}.
\]

Only causal candidates in the rolling window are eligible. Invalid positions are masked before top-k selection. This is a learned dissimilarity penalty; the implementation does not prove that CordeDLia satisfies all axioms of a mathematical metric.

### 3.2 Top-k aggregation and uncertainty fallback

The sparse candidate set is \(I_t=\operatorname{TopK}_{s\in[t-W+1,t]}a_{t,s}\). It is aggregated with a softmax over selected scores:

\[
\tilde h_t=\sum_{s\in I_t}\operatorname{softmax}(a_{t,I_t})_s v_s.
\]

HLCTC maps confidence to levels 0/1/2 using configured thresholds. A query falls back when the level is 2 or the top-1/top-2 score margin is below the ambiguity threshold. The fallback uses exact attention over the full causal prefix \(s\leq t\), with the same CordeDLia penalty. It does not attend to future positions. The fallback is per flagged query row, not a global switch.

### 3.3 CRC

The contextual resonance field uses causal prefix accumulations:

\[
F_t=
\begin{cases}
\frac{\sum_{s\le t}c_s\tilde h_s}{\sum_{s\le t}c_s},
&\sum_{s\le t}c_s>10^{-8},\\
0,&\text{otherwise}.
\end{cases}
\qquad
y_t=W_O(\tilde h_t+\sigma(g)F_t).
\]

The implementation explicitly handles the zero-denominator case. This is one causal normalized CRC realization; it is not evidence that every proposed two-index/multimodal CRC form is implemented.

## 4. Training contract and checkpoints

The inspected pretraining run used:
- 878 train, 109 validation and 126 internal-test text chunks (1,113 total);
- French project-document-derived text, grouped by source section;
- 259 byte/control symbols and 96-byte context;
- AdamW, seed 20261222, 1,700 updates, batch size 8 through update 650 and 4 thereafter;
- a separately reported 300-update supervised fine-tuning v1 phase.

The checkpoint selected on validation for pretraining is `best_arch.pt`; the SFT-v1 checkpoint is `best_arch_sft.pt`. The SFT data contains only 12 QA items (8 train, 2 validation, 2 test). The package includes selected checkpoints and aggregate metadata but omits raw corpora and source text. This means the exact historical data run cannot be reproduced from this archive alone.

## 5. ARCH_N orchestration and present NUCLEUS-6 behavior

The local `ARCHN.respond` path performs the following order:

1. authorize a request ID and local principal;
2. byte-tokenize the prompt with BOS;
3. optionally retrieve deterministic cached output;
4. run autoregressive generation if no cache hit;
5. derive an aggregate route value from the latest attention confidence metrics;
6. append a prompt/response hash audit record.

The supplied `NUCLEUS6` class is a local principal allowlist plus replay-ID control and a SHA-256 hash-chained JSONL log with `flush`/`fsync`. It is not the full six-part theoretical NUCLEUS-6 supervisory architecture and has no authenticated identity provider, distributed quorum, signed trust-root lifecycle, mobile OS sandbox or central policy authority.

The supplied MPS-ADN codec is a classical TT-SVD tensor compression routine with reconstruction-error fallback, checksum, ACL and TTL metadata. It is not connected to every layer's K/V cache. The output cache is used only under deterministic inference conditions (`temperature <= 0`). No quantum-computing advantage is claimed.

## 6. Source-to-code traceability matrix

| Proposed mechanism / source family | Observed implementation | Status |
|---|---|---|
| Four views CHAR/ST/EMB/HME in current ARCH_ULTIME implementation | Four embeddings/features; HME uses left-padded causal convolutions; masked normalized fusion | Implemented and causally used |
| Five-view ACCE described in ARCH 1.0 | Separate ARCH 1.0 release contains a different model/tokenizer and its own five-view code | Not ported byte-for-byte into ARCH_ULTIME |
| Super-Cord / CordeDLia scoring | Cord features and weighted dissimilarity affect attention scores | Partial; metric axioms not proven |
| Local sparse/top-k attention | Causal rolling window W=24 and fixed top-k=6 | Implemented |
| Exact causal fallback | Uncertainty level or score-margin condition replaces sparse row with full causal prefix | Implemented and causally used |
| CRC causal field | Prefix cumulative weighted mean with explicit zero case and learned gate | Partial realization |
| KV pre-calculation | Q/K/V projections computed once per layer call, reused within sparse/fallback operations | Partial; no persistent or cross-layer cache |
| Dynamic key gating | No learned gate suppresses keys before attention projection | Absent |
| HLCTC_s subspace pruning | No learned/selected feature-subspace mask restricts K/V subspaces | Absent |
| TSN-Core-controlled variable beam-gating | Fixed top-k; no dynamic \(\gamma\) selected from TSN criticality | Absent |
| Multi-path attention routing | One attention path per block; no parallel \(P_i\) paths and learned \(\alpha_i\) controller | Absent |
| NUCLEUS-6 six modules (TSN, Mobile Sandbox, Phase-0, COF, ADN_emb_com, HLCTC) | Local allowlist, replay checks and hash chain only in ARCH_N | Incomplete / substantially absent |
| MPS-ADN / TT-SVD | Classical compression codec with fallback and metadata | Implemented as utility, not as per-layer K/V storage |
| HME/SHMEF, PQ/HNSW, VPU and related hardware/proposal optimizations | Not represented as active components in the released model graph | Absent or not demonstrated |
| LoRA | Low-rank additive branches exist; historical pretraining and SFT trained all weights | Implemented, but not LoRA-only training |
| Data provenance | Source-derived corpus manifest and split metadata | Partial; raw data excluded |

## 7. Optimization decision

The following are sensible experimental directions, not validated default changes:

- Dynamic key gating and subspace pruning require ablations showing that removed keys/features do not degrade held-out loss or generation.
- Variable beam-gating requires a defined, calibrated TSN criticality signal and a safe exact fallback.
- Multi-path routing requires additional compute and a learned controller; it must be benchmarked against the same parameter and latency budget.
- Persistent KV caching is useful only after a cache-validity contract is defined for every layer, position, tokenizer state and model revision. Inter-layer reuse is not valid by assumption because each layer has different projections.
- NUCLEUS-6 monitors need explicit threat models, trust-root enrollment, authenticated identities, fail-closed behavior, external audit storage and adversarial tests before production security claims.
- Claimed percentage savings in source equations are design targets, not measured results of this package.

These modules were not silently added to the neural graph: doing so without training, ablation, invariance tests and matched quality/latency evaluation would create a nominal implementation, not a validated faithful one.

## 8. Evaluation conclusions

The supplied pretraining comparison shows lower internal byte cross-entropy for ARCH than the compact Transformer, but the Transformer is much faster on CPU. Both models are small and trained on a project-derived corpus. The source evaluation reports incoherent neural samples and explicitly fails the conversational-quality gate. The right status is `RESEARCH_ONLY`, not production-ready.

The separate four-view ACCE-C-EMB adaptation is evaluated in `ARCH_ULTIME_ACCE/reports/matched_evaluation_seq96_200runs.json`. On that matched SFT protocol it has test CE 2.4141 versus 2.3989 for its ARCH baseline (worse), and median forward latency 11.872 ms versus 7.9995 ms (+48.4%). The Transformer baseline is much faster (0.512 ms) with higher test CE (2.7588). Thus ACCE-C-EMB is retained as an optional experiment, not the default.

## 9. Change-control rule for future completion

A mechanism can be marked fully implemented only when all of the following are present:
1. formal definition and explicit invariants;
2. implementation on the actual inference/training path;
3. unit tests for causality, edge cases, failure mode and no bypass;
4. ablation proving the module affects outputs as intended;
5. training or calibration appropriate to its new parameters;
6. matched latency/memory/quality reports on validation and untouched test/OOD data;
7. versioned configuration, checkpoint metadata and source hash.

A passing unit test alone cannot establish theoretical fidelity or model quality.
