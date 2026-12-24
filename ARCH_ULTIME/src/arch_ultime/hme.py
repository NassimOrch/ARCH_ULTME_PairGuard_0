from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .pq import ProductQuantizer, HNSWAuxiliaryIndex
from .adaptive import ADNEmbComAuditor


class DperDCodec:
    """Lossless dimension-per-dimension decomposition with cyclic block rotation.

    Each scalar coordinate is an independently addressable building block. Rotation
    changes storage/processing order only; inverse reconstruction is exact (up to the
    tensor's own dtype), so the semantic embedding is never discarded by DperD.
    """
    def __init__(self, d_model: int):
        self.d_model = int(d_model)
        self.rotation = 0

    def next_rotation(self) -> int:
        current = self.rotation
        self.rotation = (self.rotation + 1) % max(1, self.d_model)
        return current

    def decompose(self, x: torch.Tensor, rotation: int = 0):
        if x.shape[-1] != self.d_model:
            raise ValueError("DperD input dimension does not match codec")
        order = (torch.arange(self.d_model, device=x.device) + int(rotation)) % self.d_model
        blocks = torch.gather(
            x, -1, order.view(*([1] * (x.ndim - 1)), self.d_model).expand_as(x)
        ).unsqueeze(-1)
        return blocks, order

    def reconstruct(self, blocks: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        if blocks.shape[-2:] != (self.d_model, 1):
            raise ValueError("DperD blocks must end in [d_model, 1]")
        inverse = torch.argsort(order)
        return torch.gather(
            blocks.squeeze(-1), -1,
            inverse.view(*([1] * (blocks.ndim - 2)), self.d_model).expand(
                *blocks.shape[:-2], self.d_model)
        )

    def select(self, x: torch.Tensor, dimension_ids: torch.Tensor, rotation: int) -> torch.Tensor:
        """Select arbitrary original dimensions from the rotated scalar-block array."""
        blocks, order = self.decompose(x, rotation)
        inverse = torch.argsort(order)
        rotated_ids = inverse[dimension_ids]
        return torch.gather(blocks.squeeze(-1), -1, rotated_ids)


class HMEComposer(nn.Module):
    """Hierarchical HME materialization with SHMEF, PQ/HNSW and HME interactions.

    The operator performs:
      1. product quantization of the query;
      2. SHMEF top-group selection;
      3. bounded multi-level HNSW candidate discovery;
      4. exact reranking and selected-group-only fallback;
      5. HME-HME relational operations (causality, dependency, analogy, continuity);
      6. DperD dimension selection before relational projections.
    """
    RELATIONS = ("causality", "dependency", "analogy", "narrative_continuity")

    def __init__(self, d_model: int, blocks: int = 32, groups: int = 4,
                 pq_subspaces: int = 4, pq_centroids: int = 16, candidates: int = 8,
                 selected_groups: int = 2, active_dimension_fraction: float = 0.50):
        super().__init__()
        if blocks % groups:
            raise ValueError("HME blocks must be divisible by SHMEF groups")
        if not 0 < active_dimension_fraction <= 1:
            raise ValueError("active_dimension_fraction must be in (0,1]")
        self.d_model, self.blocks, self.groups = d_model, blocks, groups
        self.dperd = DperDCodec(d_model)
        self.adn_emb_com_auditor = ADNEmbComAuditor(max_lrec=0.12)
        self.blocks_per_group = blocks // groups
        self.candidates, self.selected_groups = int(candidates), int(selected_groups)
        self.active_dimension_fraction = float(active_dimension_fraction)
        self.active_dimension_count = max(1, int(round(d_model * self.active_dimension_fraction)))
        self.block_vectors = nn.Parameter(torch.randn(blocks, d_model) * (d_model ** -0.5))
        self.pq = ProductQuantizer(d_model, subspaces=pq_subspaces, centroids=pq_centroids)
        self.shmef = nn.Linear(d_model, groups)
        nn.init.zeros_(self.shmef.weight)
        nn.init.zeros_(self.shmef.bias)
        self.index = HNSWAuxiliaryIndex(degree=min(6, blocks - 1),
                                        search_width=max(12, candidates * 2))

        # DperD gate selects a compact set of embedding dimensions for direct HME operators.
        self.dimension_router = nn.Linear(d_model, d_model)
        self.relation_router = nn.Linear(d_model, len(self.RELATIONS))
        self.relation_projections = nn.ModuleList([
            nn.Linear(self.active_dimension_count, self.active_dimension_count, bias=False)
            for _ in self.RELATIONS
        ])
        self.interaction_scale = nn.Parameter(torch.tensor(0.10))
        self.last_metrics: dict[str, float] = {}

    def _relational_interaction(self, x: torch.Tensor, candidate_vectors: torch.Tensor,
                                candidate_scores: torch.Tensor, allowed: torch.Tensor,
                                dperd_rotation: int = 0) -> torch.Tensor:
        """Compute HME-HME operators on active DperD dimensions only."""
        bsz, seq, count, dim = candidate_vectors.shape
        active_dim = self.active_dimension_count
        dim_logits = self.dimension_router(x)
        dim_ids = dim_logits.topk(active_dim, dim=-1).indices

        if count < 2:
            self.last_metrics["hme_interaction_pairs"] = 0.0
            self.last_metrics["hme_active_dimension_count"] = float(active_dim)
            self.last_metrics["hme_active_dimension_fraction"] = float(active_dim / dim)
            return torch.zeros_like(x)

        # Re-ranking is exact after HNSW proposal; neighbors are ordered by the exact score.
        order = candidate_scores.argsort(dim=-1, descending=True)
        candidate_vectors = torch.gather(
            candidate_vectors, 2, order.unsqueeze(-1).expand(-1, -1, -1, dim))
        candidate_scores = torch.gather(candidate_scores, 2, order)
        allowed = torch.gather(allowed, 2, order)

        left = candidate_vectors[:, :, :-1, :]
        right = candidate_vectors[:, :, 1:, :]
        left_ids = dim_ids.unsqueeze(2).expand(-1, -1, count - 1, -1)
        left_compact = self.dperd.select(left, left_ids, dperd_rotation)
        right_compact = self.dperd.select(right, left_ids, dperd_rotation)

        # A pair is eligible only when both HME blocks belong to active SHMEF groups.
        pair_valid = allowed[:, :, :-1] & allowed[:, :, 1:]
        pair_logits = 0.5 * (candidate_scores[:, :, :-1] + candidate_scores[:, :, 1:])
        pair_logits = pair_logits.masked_fill(~pair_valid, torch.finfo(pair_logits.dtype).min)
        has_pair = pair_valid.any(dim=-1, keepdim=True)
        pair_weights = torch.softmax(pair_logits, dim=-1)
        pair_weights = torch.where(has_pair, pair_weights, torch.zeros_like(pair_weights))

        # HME operator algebra: direct causal, dependency, analogy and narrative relations.
        relation_inputs = (
            left_compact * right_compact,                  # causality / co-activation
            left_compact + right_compact,                  # dependency / composition
            left_compact - right_compact,                  # analogy / directional delta
            0.5 * (left_compact + right_compact),           # narrative continuity
        )
        relation_contexts = []
        for projection, relation in zip(self.relation_projections, relation_inputs):
            projected = torch.tanh(projection(relation))
            context = (pair_weights.unsqueeze(-1) * projected).sum(dim=2)
            relation_contexts.append(context)
        relation_stack = torch.stack(relation_contexts, dim=-2)
        relation_weights = torch.softmax(self.relation_router(x), dim=-1)
        learned_interaction = (relation_weights.unsqueeze(-1) * relation_stack).sum(dim=-2)

        # Additional theory-defined HME-HME operators are computed directly on
        # the same active DperD slice (no extra trainable parameters or state keys).
        # This keeps checkpoint compatibility while making each operator causal.
        dot = (left_compact * right_compact).sum(dim=-1, keepdim=True)
        dot_context = (dot / max(1, active_dim) ** 0.5).expand_as(left_compact)

        left_centered = left_compact - left_compact.mean(dim=-1, keepdim=True)
        right_centered = right_compact - right_compact.mean(dim=-1, keepdim=True)
        correlation = (left_centered * right_centered).sum(dim=-1, keepdim=True) / (
            torch.linalg.vector_norm(left_centered, dim=-1, keepdim=True)
            * torch.linalg.vector_norm(right_centered, dim=-1, keepdim=True)
        ).clamp_min(1e-6)
        correlation_context = correlation.clamp(-1.0, 1.0).expand_as(left_compact)

        semantic_and = torch.minimum(torch.sigmoid(left_compact), torch.sigmoid(right_compact))
        semantic_or = torch.maximum(torch.sigmoid(left_compact), torch.sigmoid(right_compact))
        projection_context = 0.5 * (left_compact + right_compact)
        contextual_update = torch.tanh(
            projection_context + 0.1 * (left_compact - right_compact)
        )
        auxiliary_contexts = torch.stack((
            torch.tanh(dot_context),
            correlation_context,
            2.0 * semantic_and - 1.0,
            2.0 * semantic_or - 1.0,
            torch.tanh(projection_context),
            contextual_update,
        ), dim=-2)
        auxiliary = (pair_weights.unsqueeze(-1).unsqueeze(-1) * auxiliary_contexts).sum(dim=2).mean(dim=-2)
        # Learned four-relation algebra is primary; deterministic operators provide
        # a bounded complementary context, never an alternate retrieval bypass.
        compact_interaction = learned_interaction + 0.10 * auxiliary

        # Scatter only active DperD dimensions back into the HME embedding.
        full_interaction = torch.zeros_like(x).scatter(-1, dim_ids, compact_interaction)
        self.last_metrics["hme_interaction_pairs"] = float(pair_valid.sum().detach().cpu())
        self.last_metrics["hme_interaction_queries"] = float(has_pair.sum().detach().cpu())
        self.last_metrics["hme_active_dimension_count"] = float(active_dim)
        self.last_metrics["hme_active_dimension_fraction"] = float(active_dim / dim)
        self.last_metrics["hme_relation_causality_weight"] = float(
            relation_weights[..., 0].mean().detach().cpu())
        self.last_metrics["hme_relation_dependency_weight"] = float(
            relation_weights[..., 1].mean().detach().cpu())
        self.last_metrics["hme_relation_analogy_weight"] = float(
            relation_weights[..., 2].mean().detach().cpu())
        self.last_metrics["hme_relation_continuity_weight"] = float(
            relation_weights[..., 3].mean().detach().cpu())
        self.last_metrics["hme_operator_dot_product"] = 1.0
        self.last_metrics["hme_operator_correlation"] = 1.0
        self.last_metrics["hme_operator_semantic_and"] = 1.0
        self.last_metrics["hme_operator_semantic_or"] = 1.0
        self.last_metrics["hme_operator_dimension_projection"] = 1.0
        self.last_metrics["hme_operator_contextual_update"] = 1.0
        self.last_metrics["hme_auxiliary_operator_norm"] = float(
            auxiliary.detach().float().norm(dim=-1).mean().cpu())
        return full_interaction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Lossless DperD split/rotate/reconstruct. Rotation alters the block order,
        # not the represented vector, and the round-trip is checked on every call.
        dperd_rotation = self.dperd.next_rotation()
        dperd_blocks, dperd_order = self.dperd.decompose(x, dperd_rotation)
        reconstructed = self.dperd.reconstruct(dperd_blocks, dperd_order)
        reconstruction_error = (reconstructed - x).abs().amax()
        lrec = self.adn_emb_com_auditor.audit_reconstruction(x, reconstructed)
        if (not torch.equal(reconstructed, x)) or bool((lrec > self.adn_emb_com_auditor.max_lrec).any()):
            raise RuntimeError("DperD reconstruction failed ADN_emb_com Lrec audit")
        x = reconstructed
        quantized, codes = self.pq(x)
        group_logits = self.shmef(x)
        group_probs = torch.softmax(group_logits, dim=-1)
        group_ids = group_logits.topk(self.selected_groups, dim=-1).indices
        group_mask = torch.zeros_like(group_logits).scatter_(-1, group_ids, 1.0)
        group_mask = group_mask.detach() - group_probs.detach() + group_probs

        candidate_ids = self.index.search_batch(quantized, self.block_vectors, self.candidates)
        candidate_vectors = self.block_vectors[candidate_ids]
        candidate_scores = torch.einsum("...d,...kd->...k",
                                        quantized, candidate_vectors) / (self.d_model ** 0.5)
        candidate_groups = candidate_ids // self.blocks_per_group
        chosen_group = torch.gather(group_mask, -1, candidate_groups)
        allowed = chosen_group > 0.5
        has_allowed = allowed.any(dim=-1, keepdim=True)
        exact_group_fallback_tokens = int((~has_allowed).sum().detach().cpu())
        if exact_group_fallback_tokens:
            # A graph miss never disables SHMEF: exact search remains group-restricted.
            active_blocks = group_mask.repeat_interleave(self.blocks_per_group, dim=-1) > 0.5
            exact_scores = torch.einsum("...d,nd->...n", quantized,
                                        self.block_vectors) / (self.d_model ** 0.5)
            exact_scores = exact_scores.masked_fill(
                ~active_blocks, torch.finfo(exact_scores.dtype).min)
            exact_ids = torch.topk(exact_scores, k=self.candidates, dim=-1).indices
            candidate_ids = torch.where(has_allowed.expand_as(candidate_ids),
                                        candidate_ids, exact_ids)
            candidate_vectors = self.block_vectors[candidate_ids]
            candidate_scores = torch.einsum("...d,...kd->...k",
                                             quantized, candidate_vectors) / (self.d_model ** 0.5)
            candidate_groups = candidate_ids // self.blocks_per_group
            allowed = torch.gather(group_mask, -1, candidate_groups) > 0.5
        candidate_scores = candidate_scores.masked_fill(
            ~allowed, torch.finfo(candidate_scores.dtype).min)
        weights = torch.softmax(candidate_scores, dim=-1)
        materialized = (weights.unsqueeze(-1) * candidate_vectors).sum(dim=-2)

        # Interactions are evaluated on a compact DperD slice, then fused with HME retrieval.
        interaction = self._relational_interaction(
            x, candidate_vectors, candidate_scores, allowed, dperd_rotation=dperd_rotation)
        output = materialized + torch.tanh(self.interaction_scale) * interaction

        self.last_metrics.update({
            "hme_candidate_count": float(candidate_ids.size(-1)),
            "shmef_active_groups": float(self.selected_groups),
            "pq_code_count": float(codes.numel()),
            "hme_materialized_tokens": float(x.shape[0] * x.shape[1]),
            "hme_hnsw_coverage_fraction": float(has_allowed.float().mean().detach().cpu()),
            "hme_exact_group_fallback_tokens": float(exact_group_fallback_tokens),
            "hme_active_blocks_per_token": float(self.selected_groups * self.blocks_per_group),
            "hme_hnsw_levels": float(self.index.max_level + 1),
            "hme_dperd_enabled": 1.0,
            "hme_dperd_lossless_roundtrip": 1.0,
            "hme_dperd_reconstruction_max_error": float(reconstruction_error.detach().cpu()),
            "hme_dperd_rotation_offset": float(dperd_rotation),
            "hme_dperd_scalar_blocks_per_embedding": float(self.d_model),
            "hme_adn_emb_com_lrec_max": float(lrec.detach().max().cpu()),
            "hme_adn_emb_com_lrec_mean": float(lrec.detach().mean().cpu()),
            "hme_adn_emb_com_lrec_valid": 1.0,
            "hme_hnsw_exact_rerank": 1.0,
            "hme_shmef_enforced": 1.0,
            "hme_hnsw_graph_candidate_comparisons": float(
                self.index.last_search_metrics.get("candidate_comparisons", 0.0)),
            "hme_hnsw_dense_equivalent_comparisons": float(
                self.index.last_search_metrics.get("possible_dense_comparisons", 0.0)),
            "hme_hnsw_exact_fallback_rows": float(
                self.index.last_search_metrics.get("exact_fallback_rows", 0.0)),
            "hme_hnsw_mean_visited_nodes": float(
                self.index.last_search_metrics.get("mean_visited_nodes", 0.0)),
        })
        return output
