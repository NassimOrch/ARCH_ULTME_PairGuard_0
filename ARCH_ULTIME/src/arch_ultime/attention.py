from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .cord import CordeDLia, SuperCordEncoder
from .governance import HLCTC
from .adaptive import DynamicKeyGate, HLCTCSubspaceController, NucleusImmuneStack
from .cache import AttentionKVCache, SharedKVCache


def sparse_project(module: nn.Module, x: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Project only selected token rows; inactive keys never enter the K/V linear layer."""
    if x.ndim != 3 or gate.shape != (*x.shape[:2], 1):
        raise ValueError("sparse_project expects x=[B,T,D], gate=[B,T,1]")
    active = gate.squeeze(-1) > 0.5
    flat_mask = active.reshape(-1)
    indices = torch.nonzero(flat_mask, as_tuple=False).flatten()
    out_features = getattr(module, "out_features", None)
    if out_features is None:
        out_features = getattr(getattr(module, "base", None), "out_features", None)
    if out_features is None:
        raise TypeError("projection module must expose out_features or base.out_features")
    flat_x = (x * gate).reshape(-1, x.shape[-1])
    flat_out = x.new_zeros((flat_x.size(0), int(out_features)))
    if indices.numel():
        selected = flat_x.index_select(0, indices)
        projected = module(selected)
        flat_out = flat_out.index_copy(0, indices, projected)
    return flat_out.reshape(*x.shape[:2], int(out_features)), int(indices.numel())


def keep_first_key(gate: torch.Tensor) -> torch.Tensor:
    """Keep one causal anchor so every query has at least one eligible prefix key."""
    if gate.ndim != 3 or gate.size(1) == 0:
        return gate
    return torch.cat((torch.ones_like(gate[:, :1]), gate[:, 1:]), dim=1)


def active_feature_indices(subspace_gates: torch.Tensor, groups: int,
                           group_size: int, active_groups: int) -> torch.Tensor:
    """Return compact feature indices for the active HLCTC_s groups per query."""
    selected_groups = torch.topk(subspace_gates, k=active_groups, dim=-1).indices
    offsets = torch.arange(group_size, device=subspace_gates.device)
    return (selected_groups.unsqueeze(-1) * group_size + offsets).reshape(
        *subspace_gates.shape[:-1], active_groups * group_size)


def gather_query_features(x: torch.Tensor, feature_ids: torch.Tensor) -> torch.Tensor:
    return torch.gather(x, -1, feature_ids)


def gather_key_features(x: torch.Tensor, feature_ids: torch.Tensor) -> torch.Tensor:
    """Gather per-query feature ids from [B,Tq,Tk,D] or [B,T,W,D] key/value tensors."""
    expanded = feature_ids.unsqueeze(-2).expand(*x.shape[:-1], feature_ids.size(-1))
    return torch.gather(x, -1, expanded)


def scatter_query_features(x: torch.Tensor, feature_ids: torch.Tensor,
                           full_dim: int) -> torch.Tensor:
    out = x.new_zeros((*x.shape[:-1], full_dim))
    return out.scatter(-1, feature_ids, x)


class LoRALinear(nn.Module):
    """Linear layer with additive low-rank adapter W' = W + alpha/r * B A."""
    def __init__(self, in_features: int, out_features: int, rank: int = 4, alpha: float = 8.0,
                 bias: bool = True):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.rank = int(rank)
        self.scale = float(alpha) / max(1, self.rank)
        if self.rank > 0:
            self.lora_A = nn.Parameter(torch.empty(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.rank > 0:
            y = y + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return y


class CRCField(nn.Module):
    """Causal cumulative resonance field."""
    def __init__(self, d_model: int):
        super().__init__()
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, attended: torch.Tensor, confidence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = confidence.clamp_min(0.0)
        numerator = torch.cumsum(attended * weights, dim=1)
        denominator = torch.cumsum(weights, dim=1)
        active = denominator > 1e-8
        field = torch.where(active, numerator / denominator.clamp_min(1e-8), torch.zeros_like(numerator))
        return torch.sigmoid(self.gate) * field, active.squeeze(-1)


class AttentionRevers(nn.Module):
    """ARCH Super-Attention with causal KV precomputation, gated keys, subspaces,
    TSN-criticality beam control, four paths, and a six-module immune overlay.

    Shared K/V are projected once by ARCHS and reused by every layer. Layer-local
    K/V are projected once per token and retained in an append-only inference cache.
    """
    def __init__(self, d_model: int, window: int = 32, top_k: int = 8,
                 confidence_threshold: float = 0.85, ambiguity_margin: float = 0.002,
                 route_low_threshold: float = 0.20, route_high_threshold: float = 0.70,
                 lora_rank: int = 2, min_beam: int = 2, subspace_groups: int = 8,
                 active_subspaces: int = 4, key_gate_threshold: float = 0.50,
                 layer_id: int = 0):
        super().__init__()
        self.d_model = int(d_model)
        self.layer_id = int(layer_id)
        self.window = int(window)
        self.top_k = int(top_k)
        self.min_beam = min(int(min_beam), self.top_k)
        self.confidence_threshold = float(confidence_threshold)
        self.ambiguity_margin = float(ambiguity_margin)
        self.router = HLCTC(low=route_low_threshold, high=route_high_threshold)
        self.diagnostic_confidence = torch.empty(0)
        self.diagnostic_margin = torch.empty(0)
        self.q = LoRALinear(d_model, d_model, lora_rank)
        self.k = LoRALinear(d_model, d_model, lora_rank)
        self.v = LoRALinear(d_model, d_model, lora_rank)
        self.out = LoRALinear(d_model, d_model, lora_rank)
        self.key_gate = DynamicKeyGate(d_model, threshold=key_gate_threshold)
        self.subspace = HLCTCSubspaceController(d_model, groups=subspace_groups,
                                                active_groups=active_subspaces)
        self.cord_encoder = SuperCordEncoder(d_model)
        self.distance = CordeDLia()
        self.distance_strength = nn.Parameter(torch.tensor(0.4))
        self.path_router = nn.Linear(d_model + 1, 4)
        nn.init.zeros_(self.path_router.weight)
        with torch.no_grad():
            self.path_router.bias.copy_(torch.tensor([2.0, -1.0, -1.0, -1.0]))
        self.crc = CRCField(d_model)
        self.nucleus = NucleusImmuneStack(d_model, min_beam=self.min_beam,
                                           max_beam=self.top_k, layer_id=self.layer_id)
        self.last_metrics: dict[str, float] = {}

    def train(self, mode: bool = True):
        result = super().train(mode)
        if not mode:
            # Freeze a checkpoint-specific SHA-256 manifest for K/V projection
            # weights after load_state_dict(), before inference begins.
            self.nucleus.adn_emb_com_auditor.bind_projection_modules(self.k, self.v)
        return result

    def _cord_distance(self, q_state, k_position, k_tension, k_signature, k_heat):
        dp = torch.sqrt(((q_state.position.unsqueeze(2) - k_position) ** 2).sum(-1) + 1e-8)
        dp = dp / (1.0 + dp)
        dt = (q_state.tension.unsqueeze(2) - k_tension).abs().squeeze(-1)
        ds = 1.0 - (q_state.signature.unsqueeze(2) * k_signature).sum(-1).clamp(-1.0, 1.0)
        dh = (q_state.heat.unsqueeze(2) - k_heat).abs().squeeze(-1)
        cw = F.softplus(self.distance.raw_weights)
        cw = cw / cw.sum().clamp_min(1e-8)
        dist = cw[0] * dp + cw[1] * dt + cw[2] * ds + cw[3] * dh
        return dist

    def _beam_sizes(self, risk, integrity_alarm, available, plan=None):
        sizes = self.nucleus.immunity_policy.beam_size(
            risk, integrity_alarm, min(available, self.top_k))
        if plan is not None:
            sizes = sizes.clamp(max=max(1, min(int(plan.max_active_keys), available)))
        return sizes

    def _mix_paths(self, hidden, risk, cof_gates, local, shared, prefix, decayed, plan=None):
        logits = self.path_router(torch.cat((hidden, risk.unsqueeze(-1)), dim=-1))
        weights = torch.softmax(logits, dim=-1) * cof_gates
        # VPU selects a resource-bounded two-path schedule or the full four-path schedule.
        if plan is not None and not plan.parallel_paths:
            schedule = torch.tensor([1.0, 1.0, 0.0, 0.0], device=hidden.device, dtype=hidden.dtype)
            weights = weights * schedule
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        paths = torch.stack((local, shared, prefix, decayed), dim=-2)
        mixed = (weights.unsqueeze(-1) * paths).sum(dim=-2)
        return mixed, weights

    def forward(self, x: torch.Tensor, shared_k: torch.Tensor | None = None,
                shared_v: torch.Tensor | None = None, shared_gate: torch.Tensor | None = None,
                plan=None) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        policy = self.nucleus.security.policy
        if not policy.authorize(block_id=f"attention_{self.layer_id}",
                                key_id=self.nucleus.security.poo.key_id):
            self.last_metrics = {"policy_blocked_attention": 1.0}
            return torch.zeros_like(x)
        # Stage 1: NUCLEUS-6 inspects/sanitizes hidden states before K/V projection.
        risk = self.nucleus.tsn_core(x)
        safe, quarantined = self.nucleus.mobile_sandbox(x)
        phase0_alarm = self.nucleus.phase0(x, risk)
        phase0_alarm = phase0_alarm | self.nucleus.security.phase0_cohort_vote(risk)
        cof = self.nucleus.cof(safe)
        cof = cof * self.nucleus.security.cof.multipliers(device=cof.device, dtype=cof.dtype)
        promoted_mask = torch.tensor(
            [name in policy.promoted_cof for name in ("local", "shared", "prefix", "decay")],
            device=cof.device, dtype=torch.bool).view(1, 1, -1)
        cof = torch.where(promoted_mask, torch.ones_like(cof), cof)
        qmask, subspace_gates = self.subspace(safe)
        active_group_count = self.subspace.active_groups
        feature_scores = subspace_gates
        if policy.purged_subspaces:
            allowed = torch.ones((self.subspace.groups,), device=x.device, dtype=subspace_gates.dtype)
            for group_id in policy.purged_subspaces:
                if 0 <= group_id < self.subspace.groups:
                    allowed[group_id] = 0.0
            active_group_count = min(active_group_count, int(allowed.sum().item()))
            if active_group_count == 0:
                self.last_metrics = {"policy_purged_all_subspaces": 1.0}
                return torch.zeros_like(x)
            feature_scores = subspace_gates.masked_fill(
                allowed.view(1, 1, -1) <= 0, float("-inf"))
            subspace_gates = subspace_gates * allowed.view(1, 1, -1)
            qmask = subspace_gates.repeat_interleave(self.subspace.group_size, dim=-1)
        feature_ids = active_feature_indices(
            feature_scores, self.subspace.groups, self.subspace.group_size,
            active_group_count)
        active_dim = feature_ids.size(-1)
        q = self.q(safe) * qmask
        q_active = gather_query_features(q, feature_ids)

        # Stage 2: enforce a single causal anchor, then project only active key rows.
        gate, gate_probability = self.key_gate(safe)
        self.diagnostic_gate_probability = gate_probability.detach().flatten().cpu()
        gate = keep_first_key(gate)
        k, projected_k = sparse_project(self.k, safe, gate)
        v, projected_v = sparse_project(self.v, safe, gate)
        integrity_alarm = self.nucleus.adn_emb_com_auditor(k, v, gate, subspace_gates)
        effective_gate = gate * (~integrity_alarm).unsqueeze(-1).to(gate.dtype)
        subspace_alarm = (~torch.isfinite(subspace_gates).all(dim=-1)) | (
            (subspace_gates > 0.5).sum(dim=-1) < 1)
        force_fallback = phase0_alarm | quarantined | integrity_alarm | subspace_alarm
        self.diagnostic_confidence = (1.0 - risk).detach().flatten().cpu()
        self.diagnostic_risk = risk.detach().flatten().cpu()

        # Stage 3: local causal window. HLCTC_s gathers only active feature blocks,
        # so the score/value contractions operate on A/G of the model width.
        offsets = torch.arange(self.window - 1, -1, -1, device=x.device)
        t = torch.arange(seq_len, device=x.device).unsqueeze(1)
        idx = (t - offsets.unsqueeze(0)).clamp_min(0)
        temporal_valid = t - offsets.unsqueeze(0) >= 0
        k_win, v_win = k[:, idx, :], v[:, idx, :]
        gate_win = effective_gate[:, idx, :].squeeze(-1) > 0.5
        valid = temporal_valid.unsqueeze(0) & gate_win
        k_win_active = gather_key_features(k_win, feature_ids)
        v_win_active = gather_key_features(v_win, feature_ids)
        scores = (q_active.unsqueeze(2) * k_win_active).sum(-1) / (dim ** 0.5)
        cord_state = self.cord_encoder(safe)
        dist = self._cord_distance(
            cord_state, cord_state.position[:, idx, :], cord_state.tension[:, idx, :],
            cord_state.signature[:, idx, :], cord_state.heat[:, idx, :])
        scores = scores - F.softplus(self.distance_strength) * dist
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)

        max_keep = min(self.top_k, self.window)
        top_scores, top_idx = torch.topk(scores, k=max_keep, dim=-1)
        selected_valid = torch.gather(valid, 2, top_idx)
        beam_sizes = self._beam_sizes(risk, integrity_alarm, max_keep, plan)
        beam_alarm = self.nucleus.immunity_policy.audit_beam(beam_sizes, max_keep)
        rank = torch.arange(max_keep, device=x.device).view(1, 1, -1)
        beam_mask = rank < beam_sizes.unsqueeze(-1)
        selected_valid = selected_valid & beam_mask
        top_scores = top_scores.masked_fill(~selected_valid, torch.finfo(scores.dtype).min)
        probs = torch.softmax(top_scores, dim=-1)
        selected_values = torch.gather(
            v_win_active, 2,
            top_idx.unsqueeze(-1).expand(-1, -1, -1, active_dim))
        local_active = (probs.unsqueeze(-1) * selected_values).sum(dim=2)
        local = scatter_query_features(local_active, feature_ids, dim)

        # Stage 4: exact causal prefix fallback, still restricted to the query's active subspaces.
        if max_keep >= 2:
            margin = top_scores[..., 0] - top_scores[..., 1]
            two_or_more = valid.sum(dim=-1) >= 2
            margin = torch.where(two_or_more, margin,
                                 torch.full_like(margin, float("inf")))
        else:
            margin = torch.full((bsz, seq_len), float("inf"), device=x.device, dtype=x.dtype)
        risk_alarm = risk > self.confidence_threshold
        ambiguity_alarm = margin < self.ambiguity_margin
        phase0_or_quarantine_alarm = phase0_alarm | quarantined
        security_review = self.nucleus.security.review(
            risk, phase0_alarm, quarantined, integrity_alarm, beam_alarm,
            subspace_alarm, memory_alarm=self.nucleus.immunity_policy.memory_budget_alarm(plan))
        security_force = torch.full_like(
            risk, bool(security_review["force_fallback"]), dtype=torch.bool)
        uncertain = force_fallback | beam_alarm | risk_alarm | ambiguity_alarm | security_force
        base_fallback = force_fallback | beam_alarm | risk_alarm
        self.diagnostic_fallback_base = base_fallback.detach().flatten().cpu()
        fallback_count = int(uncertain.sum().detach().cpu())
        if fallback_count:
            batch_ids, query_ids = torch.nonzero(uncertain, as_tuple=True)
            row_feature_ids = feature_ids[batch_ids, query_ids]
            q_rows = q_active[batch_ids, query_ids]
            row_ids_expanded = row_feature_ids.unsqueeze(1).expand(-1, seq_len, -1)
            k_rows = torch.gather(k[batch_ids], -1, row_ids_expanded)
            v_rows = torch.gather(v[batch_ids], -1, row_ids_expanded)
            dense_scores = (k_rows * q_rows.unsqueeze(1)).sum(-1) / (dim ** 0.5)
            pos = torch.arange(seq_len, device=x.device).unsqueeze(0)
            dense_valid = (pos <= query_ids.unsqueeze(1)) & (
                effective_gate[batch_ids].squeeze(-1) > 0.5)
            no_valid = ~dense_valid.any(-1)
            if no_valid.any():
                dense_valid[no_valid, query_ids[no_valid]] = True
            dense_scores = dense_scores.masked_fill(~dense_valid,
                                                    torch.finfo(x.dtype).min)
            cord_dim = cord_state.position.size(-1)
            qp = cord_state.position[batch_ids].gather(
                1, query_ids[:, None, None].expand(-1, 1, cord_dim))
            qt = cord_state.tension[batch_ids].gather(
                1, query_ids[:, None, None].expand(-1, 1, 1))
            qs = cord_state.signature[batch_ids].gather(
                1, query_ids[:, None, None].expand(-1, 1, cord_dim))
            qh = cord_state.heat[batch_ids].gather(
                1, query_ids[:, None, None].expand(-1, 1, 1))
            ddp = torch.sqrt(((qp - cord_state.position[batch_ids]) ** 2).sum(-1) + 1e-8)
            ddp = ddp / (1.0 + ddp)
            ddt = (qt - cord_state.tension[batch_ids]).abs().squeeze(-1)
            dds = 1.0 - (qs * cord_state.signature[batch_ids]).sum(-1).clamp(-1.0, 1.0)
            ddh = (qh - cord_state.heat[batch_ids]).abs().squeeze(-1)
            cw = F.softplus(self.distance.raw_weights)
            cw = cw / cw.sum().clamp_min(1e-8)
            dense_dist = cw[0] * ddp + cw[1] * ddt + cw[2] * dds + cw[3] * ddh
            dense_scores = dense_scores - F.softplus(self.distance_strength) * dense_dist
            dense_probs = torch.softmax(dense_scores, dim=-1)
            dense_active = (dense_probs.unsqueeze(1) @ v_rows).squeeze(1)
            dense_rows = scatter_query_features(dense_active, row_feature_ids, dim)
            local = local.clone()
            local[batch_ids, query_ids] = dense_rows
        else:
            dense_probs = None

        # Stage 5: shared inter-layer attention is also contracted only over active subspaces.
        if shared_k is not None and shared_v is not None:
            shared_k_expanded = shared_k.unsqueeze(1).expand(-1, seq_len, -1, -1)
            shared_v_expanded = shared_v.unsqueeze(1).expand(-1, seq_len, -1, -1)
            shared_k_active = gather_key_features(shared_k_expanded, feature_ids)
            shared_v_active = gather_key_features(shared_v_expanded, feature_ids)
            shared_scores = (q_active.unsqueeze(2) * shared_k_active).sum(-1) / (dim ** 0.5)
            if shared_gate is not None:
                shared_scores = shared_scores.masked_fill(
                    shared_gate.squeeze(-1).unsqueeze(1) <= 0.5,
                    torch.finfo(shared_scores.dtype).min)
            causal = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
                                diagonal=1)
            shared_scores = shared_scores.masked_fill(
                causal.unsqueeze(0), torch.finfo(shared_scores.dtype).min)
            shared_probs = torch.softmax(shared_scores, dim=-1)
            shared_active = (shared_probs.unsqueeze(-1) * shared_v_active).sum(dim=2)
            shared_context = scatter_query_features(shared_active, feature_ids, dim)
        else:
            shared_context = torch.zeros_like(local)

        weighted_v = v * effective_gate
        run_four_paths = plan is None or bool(plan.parallel_paths)
        if run_four_paths:
            prefix_den = torch.cumsum(effective_gate, dim=1).clamp_min(1e-6)
            prefix_full = torch.cumsum(weighted_v, dim=1) / prefix_den
            prefix = scatter_query_features(
                gather_query_features(prefix_full, feature_ids), feature_ids, dim)

            decay = torch.exp(-torch.arange(self.window - 1, -1, -1, device=x.device,
                                            dtype=x.dtype) / max(1.0, self.window / 3.0))
            decay = decay.view(1, 1, self.window, 1)
            decay_k = (gate_win & temporal_valid.unsqueeze(0)).unsqueeze(-1).to(x.dtype) * decay
            decayed_full = (v_win * decay_k).sum(dim=2) / decay_k.sum(dim=2).clamp_min(1e-6)
            decayed = scatter_query_features(
                gather_query_features(decayed_full, feature_ids), feature_ids, dim)
        else:
            # The linear VPU schedule does not compute the prefix/decay branches.
            # Their COF gates are zeroed so lifecycle tracking sees them as inactive.
            prefix = torch.zeros_like(local)
            decayed = torch.zeros_like(local)
            cof = cof.clone()
            cof[..., 2:4] = 0.0

        mixed, path_weights = self._mix_paths(
            safe, risk, cof, local, shared_context, prefix, decayed, plan)
        self.nucleus.security.cof.observe(
            cof, risk, [local, shared_context, prefix, decayed], safe)

        crc_context, crc_active = self.crc(mixed, cord_state.confidence)
        crc_scale = cof[..., 3:4]
        result = self.out(mixed + crc_context * crc_scale)
        self.diagnostic_margin = torch.where(
            torch.isfinite(margin), margin.detach(),
            torch.full_like(margin.detach(), float("inf"))).flatten().cpu()
        self.last_metrics = {
            "fallback_queries": float(fallback_count),
            "query_count": float(bsz * seq_len),
            "fallback_fraction": float(fallback_count / max(1, bsz * seq_len)),
            "fallback_due_risk_queries": float(risk_alarm.sum().detach().cpu()),
            "fallback_due_ambiguity_queries": float(ambiguity_alarm.sum().detach().cpu()),
            "fallback_due_phase0_or_quarantine_queries": float(phase0_or_quarantine_alarm.sum().detach().cpu()),
            "crc_inactive_queries": float((~crc_active).sum().detach().cpu()),
            "mean_confidence": float((1.0 - risk).mean().detach().cpu()),
            "mean_tsn_criticality": float(risk.mean().detach().cpu()),
            "mean_gate_keep_fraction": float((gate > 0.5).float().mean().detach().cpu()),
            "mean_gate_probability": float(gate_probability.mean().detach().cpu()),
            "active_subspace_fraction": float((subspace_gates > 0.5).float().mean().detach().cpu()),
            "subspace_compute_fraction": float(active_dim / max(1, dim)),
            "subspace_active_feature_count": float(active_dim),
            "mean_dynamic_beam": float(beam_sizes.float().mean().detach().cpu()),
            "quarantined_queries": float(quarantined.sum().detach().cpu()),
            "integrity_alarm_queries": float(integrity_alarm.sum().detach().cpu()),
            "adn_nonfinite_alarms": float(self.nucleus.adn_emb_com_auditor.last_diagnostics["nonfinite_alarm"].sum().detach().cpu()),
            "adn_overactivation_alarms": float(self.nucleus.adn_emb_com_auditor.last_diagnostics["overactivation_alarm"].sum().detach().cpu()),
            "adn_drift_alarms": float(self.nucleus.adn_emb_com_auditor.last_diagnostics["drift_alarm"].sum().detach().cpu()),
            "adn_subspace_alarms": float(self.nucleus.adn_emb_com_auditor.last_diagnostics["subspace_alarm"].sum().detach().cpu()),
            "subspace_incoherent_queries": float(subspace_alarm.sum().detach().cpu()),
            "beam_anomaly_queries": float(beam_alarm.sum().detach().cpu()),
            "memory_budget_alarm": float(self.nucleus.immunity_policy.memory_budget_alarm(plan)),
            "estimated_activation_bytes": float(0 if plan is None else plan.estimated_activation_bytes),
            "route_0_queries": float((risk < 0.35).sum().detach().cpu()),
            "route_1_queries": float(((risk >= 0.35) & (risk < 0.70)).sum().detach().cpu()),
            "route_2_queries": float((risk >= 0.70).sum().detach().cpu()),
            "path_local_mean": float(path_weights[..., 0].mean().detach().cpu()),
            "path_shared_mean": float(path_weights[..., 1].mean().detach().cpu()),
            "path_prefix_mean": float(path_weights[..., 2].mean().detach().cpu()),
            "path_decay_mean": float(path_weights[..., 3].mean().detach().cpu()),
            "vpu_backend": 0.0 if plan is None else {"cpu": 0.0, "cuda": 1.0, "mps": 2.0, "xpu": 3.0}.get(plan.compute_backend, -1.0),
            "vpu_path_compute_count": 4.0 if run_four_paths else 2.0,
            "shared_kv_reused": float(shared_k is not None),
            "shared_kv_bytes": float(0 if shared_k is None else shared_k.numel() * shared_k.element_size() * 2),
            "kv_key_projection_tokens": float(projected_k),
            "kv_value_projection_tokens": float(projected_v),
            "nucleus_tsn_core_invoked": 1.0,
            "nucleus_mobile_sandbox_invoked": 1.0,
            "nucleus_phase0_invoked": 1.0,
            "nucleus_cof_invoked": 1.0,
            "nucleus_adn_emb_com_auditor_invoked": 1.0,
            "nucleus_immunity_policy_invoked": 1.0,
            "kv_keys_projected_once_for_layer": float(projected_k),
            "security_poo_signed_events": float(self.nucleus.security.signed_events),
            "security_poo_chain_valid": float(self.nucleus.security.poo.verify_chain()),
            "security_policy_version": float(self.nucleus.security.policy.version),
            "security_review_score": float(security_review["score"]),
            "cof_active_components": float(sum(
                1 for state in self.nucleus.security.cof.states.values()
                if state in {"SEMI_ACTIVE", "ACTIVE"})),
        }
        return result

    def forward_step(self, x: torch.Tensor, cache: AttentionKVCache,
                     shared_cache: SharedKVCache, plan=None) -> torch.Tensor:
        # x is exactly one token; shared K/V has already been projected at model level.
        policy = self.nucleus.security.policy
        if not policy.authorize(block_id=f"attention_{self.layer_id}",
                                key_id=self.nucleus.security.poo.key_id):
            self.last_metrics = {"policy_blocked_attention": 1.0}
            return torch.zeros_like(x)
        risk = self.nucleus.tsn_core(x)
        safe, quarantined = self.nucleus.mobile_sandbox(x)
        phase0 = self.nucleus.phase0(x, risk) | self.nucleus.security.phase0_cohort_vote(risk)
        cof = self.nucleus.cof(safe)
        cof = cof * self.nucleus.security.cof.multipliers(device=cof.device, dtype=cof.dtype)
        promoted_mask = torch.tensor(
            [name in policy.promoted_cof for name in ("local", "shared", "prefix", "decay")],
            device=cof.device, dtype=torch.bool).view(1, 1, -1)
        cof = torch.where(promoted_mask, torch.ones_like(cof), cof)
        qmask, subspace_gates = self.subspace(safe)
        active_group_count = self.subspace.active_groups
        feature_scores = subspace_gates
        if policy.purged_subspaces:
            allowed = torch.ones((self.subspace.groups,), device=x.device, dtype=subspace_gates.dtype)
            for group_id in policy.purged_subspaces:
                if 0 <= group_id < self.subspace.groups:
                    allowed[group_id] = 0.0
            active_group_count = min(active_group_count, int(allowed.sum().item()))
            if active_group_count == 0:
                self.last_metrics = {"policy_purged_all_subspaces": 1.0}
                return torch.zeros_like(x)
            feature_scores = subspace_gates.masked_fill(
                allowed.view(1, 1, -1) <= 0, float("-inf"))
            subspace_gates = subspace_gates * allowed.view(1, 1, -1)
            qmask = subspace_gates.repeat_interleave(self.subspace.group_size, dim=-1)
        feature_ids = active_feature_indices(
            feature_scores, self.subspace.groups, self.subspace.group_size,
            active_group_count)
        active_dim = feature_ids.size(-1)
        q = self.q(safe) * qmask
        q_active = gather_query_features(q, feature_ids)

        gate, gate_probability = self.key_gate(safe)
        self.diagnostic_gate_probability = gate_probability.detach().flatten().cpu()
        if cache.length == 0 or not bool((cache.gate > 0.5).any()):
            gate = torch.ones_like(gate)
        k, projected_k = sparse_project(self.k, safe, gate)
        v, projected_v = sparse_project(self.v, safe, gate)
        cord = self.cord_encoder(safe)
        cache.append(k, v, gate, cord, subspace_gates)

        shared_k_active = gather_key_features(
            shared_cache.key.unsqueeze(1), feature_ids)
        shared_v_active = gather_key_features(
            shared_cache.value.unsqueeze(1), feature_ids)
        shared_scores = (q_active.unsqueeze(2) * shared_k_active).sum(-1) / (
            self.d_model ** 0.5)
        shared_scores = shared_scores.masked_fill(
            shared_cache.gate.squeeze(-1).unsqueeze(1) <= 0.5,
            torch.finfo(shared_scores.dtype).min)
        shared_probs = torch.softmax(shared_scores, dim=-1)
        shared_active = (shared_probs.unsqueeze(-1) * shared_v_active).sum(dim=2)
        shared_context = scatter_query_features(shared_active, feature_ids, self.d_model)

        all_k, all_v = cache.key, cache.value
        integrity = self.nucleus.adn_emb_com_auditor(all_k, all_v, cache.gate, cache.subspace_gates)
        current_integrity = integrity[:, -1:]
        effective_all_gate = (cache.gate.squeeze(-1) > 0.5) & ~integrity
        all_gate = effective_all_gate
        w = min(all_k.size(1), self.window)
        local_k, local_v = all_k[:, -w:], all_v[:, -w:]
        local_gate = all_gate[:, -w:]
        local_k_active = gather_key_features(local_k.unsqueeze(1), feature_ids)
        local_v_active = gather_key_features(local_v.unsqueeze(1), feature_ids)
        scores = (q_active.unsqueeze(2) * local_k_active).sum(-1) / (
            self.d_model ** 0.5)
        dist_p = torch.sqrt(((cord.position - cache.position[:, -w:]) ** 2).sum(-1) + 1e-8)
        dist_p = dist_p / (1.0 + dist_p)
        dist_t = (cord.tension - cache.tension[:, -w:]).abs().squeeze(-1)
        dist_s = 1.0 - (cord.signature * cache.signature[:, -w:]).sum(-1).clamp(-1.0, 1.0)
        dist_h = (cord.heat - cache.heat[:, -w:]).abs().squeeze(-1)
        cw = F.softplus(self.distance.raw_weights)
        cw = cw / cw.sum().clamp_min(1e-8)
        dist = cw[0] * dist_p + cw[1] * dist_t + cw[2] * dist_s + cw[3] * dist_h
        scores = scores - F.softplus(self.distance_strength) * dist.unsqueeze(1)
        scores = scores.masked_fill(~local_gate.unsqueeze(1), torch.finfo(scores.dtype).min)
        subspace_alarm = (~torch.isfinite(subspace_gates).all(dim=-1)) | (
            (subspace_gates > 0.5).sum(dim=-1) < 1)
        force = phase0 | quarantined | current_integrity | subspace_alarm
        max_keep = min(self.top_k, local_k.size(1))
        top_scores, top_idx = torch.topk(scores, k=max_keep, dim=-1)
        beam = self._beam_sizes(risk, current_integrity, max_keep, plan)
        beam_alarm = self.nucleus.immunity_policy.audit_beam(beam, max_keep)
        selected = torch.arange(max_keep, device=x.device).view(1, 1, -1) < beam.unsqueeze(-1)
        top_scores = top_scores.masked_fill(~selected, torch.finfo(scores.dtype).min)
        probs = torch.softmax(top_scores, dim=-1)
        selected_values = torch.gather(
            local_v_active, 2,
            top_idx.unsqueeze(-1).expand(-1, -1, -1, active_dim))
        local_active = (probs.unsqueeze(-1) * selected_values).sum(dim=2)
        local = scatter_query_features(local_active, feature_ids, self.d_model)
        if max_keep >= 2:
            margin = top_scores[..., 0] - top_scores[..., 1]
        else:
            margin = torch.full((x.size(0), 1), float("inf"), device=x.device, dtype=x.dtype)
        risk_alarm = risk > self.confidence_threshold
        ambiguity_alarm = margin < self.ambiguity_margin
        phase0_or_quarantine_alarm = phase0 | quarantined
        security_review = self.nucleus.security.review(
            risk, phase0, quarantined, current_integrity, beam_alarm,
            subspace_alarm, memory_alarm=self.nucleus.immunity_policy.memory_budget_alarm(plan))
        uncertain = force | beam_alarm | risk_alarm | ambiguity_alarm | bool(security_review["force_fallback"])
        base_fallback = force | beam_alarm | risk_alarm
        self.diagnostic_fallback_base = base_fallback.detach().flatten().cpu()
        self.diagnostic_margin = margin.detach().flatten().cpu()
        self.diagnostic_confidence = (1.0 - risk).detach().flatten().cpu()
        self.diagnostic_risk = risk.detach().flatten().cpu()
        self.diagnostic_gate_probability = gate_probability.detach().flatten().cpu()
        fallback_count = int(uncertain.sum().detach().cpu())
        if fallback_count:
            all_k_active = gather_key_features(all_k.unsqueeze(1), feature_ids)
            all_v_active = gather_key_features(all_v.unsqueeze(1), feature_ids)
            dense_scores = (q_active.unsqueeze(2) * all_k_active).sum(-1) / (
                self.d_model ** 0.5)
            dp = torch.sqrt(((cord.position - cache.position) ** 2).sum(-1) + 1e-8)
            dp = dp / (1.0 + dp)
            dt = (cord.tension - cache.tension).abs().squeeze(-1)
            ds = 1.0 - (cord.signature * cache.signature).sum(-1).clamp(-1.0, 1.0)
            dh = (cord.heat - cache.heat).abs().squeeze(-1)
            dense_dist = cw[0] * dp + cw[1] * dt + cw[2] * ds + cw[3] * dh
            dense_scores = dense_scores - F.softplus(self.distance_strength) * dense_dist.unsqueeze(1)
            dense_scores = dense_scores.masked_fill(~all_gate.unsqueeze(1), torch.finfo(scores.dtype).min)
            dense_probs = torch.softmax(dense_scores, dim=-1)
            dense_active = (dense_probs.unsqueeze(-1) * all_v_active).sum(dim=2)
            dense = scatter_query_features(dense_active, feature_ids, self.d_model)
            local = torch.where(uncertain.unsqueeze(-1), dense, local)

        run_four_paths = plan is None or bool(plan.parallel_paths)
        if run_four_paths:
            valid_gate = all_gate.unsqueeze(-1).to(cache.gate.dtype)
            prefix_full = (all_v * valid_gate).sum(dim=1, keepdim=True) / (
                valid_gate.sum(dim=1, keepdim=True).clamp_min(1e-6))
            prefix = scatter_query_features(
                gather_query_features(prefix_full, feature_ids), feature_ids, self.d_model)
            n = all_v.size(1); w = min(n, self.window)
            decay = torch.exp(-torch.arange(w - 1, -1, -1, device=x.device, dtype=x.dtype) /
                              max(1.0, self.window / 3.0)).view(1, 1, w, 1)
            recent_v = all_v[:, -w:].unsqueeze(1)
            recent_gate = valid_gate[:, -w:].unsqueeze(1)
            dw = decay * recent_gate
            decayed_full = (recent_v * dw).sum(2) / dw.sum(2).clamp_min(1e-6)
            decayed = scatter_query_features(
                gather_query_features(decayed_full, feature_ids), feature_ids, self.d_model)
        else:
            prefix = torch.zeros_like(local)
            decayed = torch.zeros_like(local)
            cof = cof.clone()
            cof[..., 2:4] = 0.0
        mixed, path_weights = self._mix_paths(
            safe, risk, cof, local, shared_context, prefix, decayed, plan)
        self.nucleus.security.cof.observe(
            cof, risk, [local, shared_context, prefix, decayed], safe)
        crc_context, crc_active = cache.append_crc(mixed, cord.confidence)
        crc_context = torch.sigmoid(self.crc.gate) * crc_context
        result = self.out(mixed + crc_context * cof[..., 3:4])
        self.last_metrics = {
            "fallback_queries": float(fallback_count),
            "query_count": float(x.size(0)),
            "fallback_fraction": float(fallback_count / max(1, x.size(0))),
            "fallback_due_risk_queries": float(risk_alarm.sum().detach().cpu()),
            "fallback_due_ambiguity_queries": float(ambiguity_alarm.sum().detach().cpu()),
            "fallback_due_phase0_or_quarantine_queries": float(phase0_or_quarantine_alarm.sum().detach().cpu()),
            "mean_tsn_criticality": float(risk.mean().detach().cpu()),
            "mean_gate_keep_fraction": float((gate > 0.5).float().mean().detach().cpu()),
            "mean_gate_probability": float(gate_probability.mean().detach().cpu()),
            "active_subspace_fraction": float((subspace_gates > 0.5).float().mean().detach().cpu()),
            "subspace_compute_fraction": float(active_dim / max(1, self.d_model)),
            "subspace_active_feature_count": float(active_dim),
            "mean_dynamic_beam": float(beam.float().mean().detach().cpu()),
            "quarantined_queries": float(quarantined.sum().detach().cpu()),
            "integrity_alarm_queries": float(current_integrity.sum().detach().cpu()),
            "adn_nonfinite_alarms": float(self.nucleus.adn_emb_com_auditor.last_diagnostics["nonfinite_alarm"].sum().detach().cpu()),
            "adn_overactivation_alarms": float(self.nucleus.adn_emb_com_auditor.last_diagnostics["overactivation_alarm"].sum().detach().cpu()),
            "adn_drift_alarms": float(self.nucleus.adn_emb_com_auditor.last_diagnostics["drift_alarm"].sum().detach().cpu()),
            "adn_subspace_alarms": float(self.nucleus.adn_emb_com_auditor.last_diagnostics["subspace_alarm"].sum().detach().cpu()),
            "path_local_mean": float(path_weights[..., 0].mean().detach().cpu()),
            "path_shared_mean": float(path_weights[..., 1].mean().detach().cpu()),
            "path_prefix_mean": float(path_weights[..., 2].mean().detach().cpu()),
            "path_decay_mean": float(path_weights[..., 3].mean().detach().cpu()),
            "vpu_backend": 0.0 if plan is None else {"cpu": 0.0, "cuda": 1.0, "mps": 2.0, "xpu": 3.0}.get(plan.compute_backend, -1.0),
            "vpu_path_compute_count": 4.0 if run_four_paths else 2.0,
            "shared_kv_reused": 1.0,
            "kv_key_projection_tokens": float(projected_k),
            "kv_value_projection_tokens": float(projected_v),
            "nucleus_tsn_core_invoked": 1.0,
            "nucleus_mobile_sandbox_invoked": 1.0,
            "nucleus_phase0_invoked": 1.0,
            "nucleus_cof_invoked": 1.0,
            "nucleus_adn_emb_com_auditor_invoked": 1.0,
            "nucleus_immunity_policy_invoked": 1.0,
            "kv_keys_projected_once_for_layer": float(projected_k),
            "security_poo_signed_events": float(self.nucleus.security.signed_events),
            "security_poo_chain_valid": float(self.nucleus.security.poo.verify_chain()),
            "security_policy_version": float(self.nucleus.security.policy.version),
            "security_review_score": float(security_review["score"]),
            "cof_active_components": float(sum(
                1 for state in self.nucleus.security.cof.states.values()
                if state in {"SEMI_ACTIVE", "ACTIVE"})),
        }
        return result
