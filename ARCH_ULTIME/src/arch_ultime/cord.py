from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class SuperCordState:
    position: torch.Tensor
    tension: torch.Tensor
    signature: torch.Tensor
    heat: torch.Tensor
    confidence: torch.Tensor
    latent: torch.Tensor
    time_index: torch.Tensor


class SuperCordEncoder(nn.Module):
    """Computable cord state: position, tension, signature, heat and confidence."""
    def __init__(self, d_model: int, cord_dim: int = 16):
        super().__init__()
        self.position = nn.Linear(d_model, cord_dim)
        self.tension = nn.Linear(d_model, 1)
        self.signature = nn.Linear(d_model, cord_dim)
        self.heat = nn.Linear(d_model, 1)
        self.confidence = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> SuperCordState:
        pos = self.position(x)
        tension = torch.tanh(self.tension(x))
        signature = F.normalize(self.signature(x), dim=-1, eps=1e-6)
        heat = torch.sigmoid(self.heat(x))
        confidence = torch.sigmoid(self.confidence(x))
        # Explicit normalized temporal metadata t_i; it is stored in the state but
        # is not silently added to CordeDLia's source-defined four-term score.
        batch, seq_len, _ = x.shape
        if seq_len <= 1:
            time_index = torch.zeros((batch, seq_len, 1), dtype=x.dtype, device=x.device)
        else:
            ti = torch.linspace(0.0, 1.0, seq_len, dtype=x.dtype, device=x.device)
            time_index = ti.view(1, seq_len, 1).expand(batch, -1, -1)
        return SuperCordState(pos, tension, signature, heat, confidence, x, time_index)


class CordeDLia(nn.Module):
    """Bounded dissimilarity; not claimed to be a metric without axiom proof."""
    def __init__(self, alpha: float = 0.25, beta: float = 0.20,
                 delta: float = 0.30, lam: float = 0.25):
        super().__init__()
        init = torch.tensor([alpha, beta, delta, lam], dtype=torch.float32).clamp_min(1e-4)
        self.raw_weights = nn.Parameter(torch.log(torch.expm1(init)))

    def forward(self, a: SuperCordState, b: SuperCordState) -> torch.Tensor:
        w = F.softplus(self.raw_weights)
        w = w / w.sum().clamp_min(1e-8)
        # Smooth norm has finite derivative at zero (including self-distance).
        dp = torch.sqrt(((a.position - b.position) ** 2).sum(dim=-1) + 1e-8)
        dt = (a.tension - b.tension).abs().squeeze(-1)
        sim_sig = (a.signature * b.signature).sum(dim=-1).clamp(-1.0, 1.0)
        ds = 1.0 - sim_sig
        dh = (a.heat - b.heat).abs().squeeze(-1)
        # Normalize the unbounded position norm to a bounded component.
        dp = dp / (1.0 + dp)
        return (w[0] * dp + w[1] * dt + w[2] * ds + w[3] * dh).clamp(0.0, 2.0)
