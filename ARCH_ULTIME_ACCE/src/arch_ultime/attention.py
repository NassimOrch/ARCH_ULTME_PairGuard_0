from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .cord import CordeDLia, SuperCordEncoder
from .governance import HLCTC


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
    """Causal cumulative resonance field; Z=0 disables the field explicitly."""
    def __init__(self, d_model: int):
        super().__init__()
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, attended: torch.Tensor, confidence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # attended [B,T,D], confidence [B,T,1]. Prefix-only aggregation is causal.
        weights = confidence.clamp_min(0.0)
        numerator = torch.cumsum(attended * weights, dim=1)
        denominator = torch.cumsum(weights, dim=1)
        active = denominator > 1e-8
        field = torch.where(active, numerator / denominator.clamp_min(1e-8), torch.zeros_like(numerator))
        return torch.sigmoid(self.gate) * field, active.squeeze(-1)


class AttentionRevers(nn.Module):
    """Local top-k Attention-Revers with exact causal dense fallback on uncertain queries.

    Candidate formation is bounded by a rolling causal window. If any query is flagged,
    exact prefix attention is calculated for flagged rows only. Candidate scoring is O(T*W*D);
    fallback rows add O(R*T*D), where R is the number of flagged queries.
    """
    def __init__(self, d_model: int, window: int = 32, top_k: int = 8,
                 confidence_threshold: float = 0.20, ambiguity_margin: float = 0.002,
                 route_low_threshold: float = 0.20, route_high_threshold: float = 0.70,
                 lora_rank: int = 2):
        super().__init__()
        self.d_model = d_model
        self.window = int(window)
        self.top_k = int(top_k)
        self.confidence_threshold = float(confidence_threshold)
        self.ambiguity_margin = float(ambiguity_margin)
        self.router = HLCTC(low=route_low_threshold, high=route_high_threshold)
        self.diagnostic_confidence = torch.empty(0)
        self.diagnostic_margin = torch.empty(0)
        self.q = LoRALinear(d_model, d_model, lora_rank)
        self.k = LoRALinear(d_model, d_model, lora_rank)
        self.v = LoRALinear(d_model, d_model, lora_rank)
        self.out = LoRALinear(d_model, d_model, lora_rank)
        self.cord_encoder = SuperCordEncoder(d_model)
        self.distance = CordeDLia()
        self.distance_strength = nn.Parameter(torch.tensor(0.4))
        self.crc = CRCField(d_model)
        self.last_metrics: dict[str, float] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.q(x), self.k(x), self.v(x)
        cords = self.cord_encoder(x)
        # [T,W] index of causal rolling-window candidates, padded on the left.
        offsets = torch.arange(self.window - 1, -1, -1, device=x.device)
        t = torch.arange(seq_len, device=x.device).unsqueeze(1)
        idx = t - offsets.unsqueeze(0)
        valid = idx >= 0
        idx_safe = idx.clamp_min(0)
        k_win = k[:, idx_safe, :]  # [B,T,W,D]
        v_win = v[:, idx_safe, :]
        q_exp = q.unsqueeze(2)
        scores = (q_exp * k_win).sum(-1) / (dim ** 0.5)

        # Pairwise cord dissimilarity, evaluated on the same causal candidate window.
        pos_q = cords.position.unsqueeze(2)
        pos_k = cords.position[:, idx_safe, :]
        dp = torch.sqrt(((pos_q - pos_k) ** 2).sum(-1) + 1e-8)
        dp = dp / (1.0 + dp)
        tau_q = cords.tension.unsqueeze(2)
        tau_k = cords.tension[:, idx_safe, :]
        dt = (tau_q - tau_k).abs().squeeze(-1)
        sig_q = cords.signature.unsqueeze(2)
        sig_k = cords.signature[:, idx_safe, :]
        ds = 1.0 - (sig_q * sig_k).sum(-1).clamp(-1.0, 1.0)
        heat_q = cords.heat.unsqueeze(2)
        heat_k = cords.heat[:, idx_safe, :]
        dh = (heat_q - heat_k).abs().squeeze(-1)
        cw = F.softplus(self.distance.raw_weights)
        cw = cw / cw.sum().clamp_min(1e-8)
        dist = cw[0] * dp + cw[1] * dt + cw[2] * ds + cw[3] * dh
        scores = scores - F.softplus(self.distance_strength) * dist
        scores = scores.masked_fill(~valid.unsqueeze(0), torch.finfo(scores.dtype).min)

        k_keep = min(self.top_k, self.window)
        top_scores, top_idx = torch.topk(scores, k=k_keep, dim=-1)
        selected_valid = torch.gather(valid.unsqueeze(0).expand(bsz, -1, -1), 2, top_idx)
        top_scores = top_scores.masked_fill(~selected_valid, torch.finfo(scores.dtype).min)
        probs = torch.softmax(top_scores, dim=-1)
        selected_values = torch.gather(v_win, 2, top_idx.unsqueeze(-1).expand(-1, -1, -1, dim))
        sparse = (probs.unsqueeze(-1) * selected_values).sum(dim=2)

        # Ambiguity is assessed from the top-2 candidate scores, with a singleton guard.
        if k_keep >= 2:
            margin = top_scores[..., 0] - top_scores[..., 1]
        else:
            margin = torch.full((bsz, seq_len), float("inf"), device=x.device, dtype=x.dtype)
        route_levels = self.router.route(cords.confidence.squeeze(-1))
        self.diagnostic_confidence = cords.confidence.detach().flatten().cpu()
        if k_keep >= 2:
            two_or_more = valid.sum(dim=-1) >= 2
            self.diagnostic_margin = torch.where(two_or_more.unsqueeze(0), margin.detach(),
                                                  torch.full_like(margin.detach(), float("inf"))).flatten().cpu()
        else:
            self.diagnostic_margin = torch.full_like(margin.detach(), float("inf")).flatten().cpu()
        uncertain = (route_levels == 2) | (margin < self.ambiguity_margin)
        fallback_count = int(uncertain.sum().detach().cpu())
        attended = sparse
        if fallback_count:
            # Exact dense prefix attention for flagged query rows only; no future positions.
            batch_ids, query_ids = torch.nonzero(uncertain, as_tuple=True)
            q_rows = q[batch_ids, query_ids]  # [R,D]
            k_rows = k[batch_ids]             # [R,T,D]
            v_rows = v[batch_ids]
            dense_scores = torch.bmm(k_rows, q_rows.unsqueeze(-1)).squeeze(-1) / (dim ** 0.5)
            pos = torch.arange(seq_len, device=x.device).unsqueeze(0)
            dense_scores = dense_scores.masked_fill(pos > query_ids.unsqueeze(1), torch.finfo(x.dtype).min)
            # Use the matching cord distance in the fallback path as in the sparse path.
            c_pos = cords.position[batch_ids]
            q_pos = c_pos.gather(1, query_ids[:, None, None].expand(-1, 1, c_pos.size(-1)))
            q_ten = cords.tension[batch_ids].gather(1, query_ids[:, None, None].expand(-1, 1, 1))
            q_sig = cords.signature[batch_ids].gather(1, query_ids[:, None, None].expand(-1, 1, c_pos.size(-1)))
            q_heat = cords.heat[batch_ids].gather(1, query_ids[:, None, None].expand(-1, 1, 1))
            ddp = torch.sqrt(((q_pos - c_pos) ** 2).sum(-1) + 1e-8)
            ddp = ddp / (1.0 + ddp)
            ddt = (q_ten - cords.tension[batch_ids]).abs().squeeze(-1)
            dds = 1.0 - (q_sig * cords.signature[batch_ids]).sum(-1).clamp(-1.0, 1.0)
            ddh = (q_heat - cords.heat[batch_ids]).abs().squeeze(-1)
            dense_dist = cw[0] * ddp + cw[1] * ddt + cw[2] * dds + cw[3] * ddh
            dense_scores = dense_scores - F.softplus(self.distance_strength) * dense_dist
            dense_probs = torch.softmax(dense_scores, dim=-1)
            dense_rows = torch.bmm(dense_probs.unsqueeze(1), v_rows).squeeze(1)
            attended = sparse.clone()
            attended[batch_ids, query_ids] = dense_rows

        crc_context, crc_active = self.crc(attended, cords.confidence)
        result = self.out(attended + crc_context)
        self.last_metrics = {
            "fallback_queries": float(fallback_count),
            "query_count": float(bsz * seq_len),
            "fallback_fraction": float(fallback_count / max(1, bsz * seq_len)),
            "crc_inactive_queries": float((~crc_active).sum().detach().cpu()),
            "mean_confidence": float(cords.confidence.mean().detach().cpu()),
            "route_0_queries": float((route_levels == 0).sum().detach().cpu()),
            "route_1_queries": float((route_levels == 1).sum().detach().cpu()),
            "route_2_queries": float((route_levels == 2).sum().detach().cpu()),
            "mean_margin": float(torch.nan_to_num(margin, nan=0.0, posinf=0.0).mean().detach().cpu()),
        }
        return result
