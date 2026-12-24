# ACCE-C-EMB — implementation formalization and limits

## 1. Data contract

The parent ARCH_ULTIME encoder returns:
- fused representation \(x\in\mathbb R^{B\times T\times d}\),
- four per-position views \(V\in\mathbb R^{B\times T\times4\times d}\), ordered CHAR, ST, EMB, HME.

The selected configuration uses \(d=48\), 4 heads, head dimension 12, a rank-8 correction map, EMB base view (index 2), two ARCH blocks, and context length 96.

## 2. Base causal attention

The selected base stream is \(B_t=x_t+V_{t,\mathrm{EMB}}\). The module projects Q/K/V with LoRA-enabled linear maps, reshapes into four heads, applies scaled dot-product attention and masks all future keys \(s>t\). A learned Super-Cord dissimilarity is subtracted from scores before softmax. The resulting context is \(A_t\).

## 3. Three causal correction branches

For each non-base view \(j\in\{\mathrm{CHAR},\mathrm{ST},\mathrm{HME}\}\), the branch computes an innovation:
\[
\Delta V^j_t=\operatorname{LN}(V^j_t-W^j_aV^{EMB}_t).
\]
It maps the innovation into positive ELU feature queries/keys and value features. Prefix states are accumulated:
\[
S_t=\sum_{i\le t}k_i\otimes v_i,\quad z_t=\sum_{i\le t}k_i,
\]
\[
c_t=\frac{q_t^\top S_t}{\max(10^{-6},q_t^\top z_t)}.
\]
This is causal linear attention over a prefix. A learned gate and an HLCTC route scale weight the projected correction. Each branch is norm-bounded to at most 25% of the base-context norm, and the combined correction is bounded by the configured correction budget (0.50 of the base norm).

HLCTC route scale:
- route 0: 1.0;
- route 1: 0.5;
- route 2: 0.0.

Route 2 therefore disables auxiliary corrections but still uses the dense causal base attention. CRC is then applied as a causal weighted prefix field and the result is projected.

## 4. What is actually integrated

- Four-view input (not five-view ACCE/META).
- Causal multi-head dense base attention.
- Three prefix-linear correction branches.
- Learned branch gates, route scaling and norm budgets.
- Super-Cord/Corde dissimilarity in base attention scores.
- Causal CRC.
- LoRA-enabled base Q/K/V/output projections.

## 5. Known incompleteness

- There is no independent META view and no META correction branch.
- The branch uncertainty head is calculated but the returned uncertainty values are not consumed by routing, loss or fallback logic.
- No separate dynamic key-gating stage, subspace-pruning stage or TSN variable beam selection is implemented in this ACCE branch.
- Base attention and pairwise Corde dissimilarity are dense in sequence length; no sublinear complexity claim applies.
- The implementation does not reproduce every original ARCH 1.0 ACCE variant or training recipe.

## 6. Training and matched results

The selected adaptation initializes all shape-compatible weights from the ARCH_ULTIME SFT-v1 checkpoint and trains only `.attn.` parameters. The final checkpoint used 120 updates, batch size 2, sequence length 96, seed 20261224, and 48,286 trainable parameters. It transferred 100 shape-compatible tensors.

On the matched SFT-v1 protocol (same 109 validation rows and 126 test rows; 96 bytes; batch 1; CPU/one thread; 5 warmups; 200 forward repeats):
- ARCH baseline test CE/byte: 2.398944; median forward 7.9995 ms.
- ACCE-C-EMB test CE/byte: 2.414107; median forward 11.8724 ms.
- Transformer test CE/byte: 2.758832; median forward 0.5122 ms.

The ACCE branch is about 0.63% worse in test CE than its ARCH baseline and 48.4% slower in median forward latency. Do not enable it by default. The metrics do not measure human-rated answer quality or end-to-end generation.

## 7. Acceptance criteria for future work

Before claiming the adaptation is complete or superior, add the missing independent view only if the formal source defines its data and semantics; use a strict causal/no-future-leakage test; connect uncertainty outputs to an explicit policy; train across sufficient authorized data and multiple seeds; evaluate held-out external data; and report peak memory plus end-to-end generation latency.
