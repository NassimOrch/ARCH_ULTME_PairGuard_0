from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import weakref
import torch
from torch import nn
import torch.nn.functional as F

from .nucleus_security import NUCLEUSRuntimeSupervisor


class DynamicKeyGate(nn.Module):
    """Per-token key gate computed before K/V projection (straight-through hard mask)."""
    def __init__(self, d_model: int, threshold: float = 0.50, bias_init: float = 1.0):
        super().__init__()
        self.proj = nn.Linear(d_model, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, bias_init)
        self.threshold = float(threshold)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        soft = torch.sigmoid(self.proj(x))
        hard = (soft >= self.threshold).to(soft.dtype)
        # Preserve gradients through the soft probability while using a hard forward decision.
        straight_through = hard.detach() - soft.detach() + soft
        return straight_through, soft


class HLCTCSubspaceController(nn.Module):
    """HLCTC_s selects active feature subspaces independently for every query token."""
    def __init__(self, d_model: int, groups: int = 8, active_groups: int = 4):
        super().__init__()
        if d_model % groups:
            raise ValueError("d_model must be divisible by the number of subspaces")
        if not 1 <= active_groups <= groups:
            raise ValueError("active_groups must be in [1, groups]")
        self.d_model, self.groups, self.active_groups = d_model, groups, active_groups
        self.group_size = d_model // groups
        self.controller = nn.Linear(d_model, groups)
        nn.init.zeros_(self.controller.weight)
        nn.init.zeros_(self.controller.bias)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.controller(hidden)
        # Learnable soft gates, with hard top-k subspace activation in the forward pass.
        soft = torch.softmax(logits, dim=-1)
        idx = torch.topk(logits, k=self.active_groups, dim=-1).indices
        hard = torch.zeros_like(logits).scatter_(-1, idx, 1.0)
        gates = hard.detach() - soft.detach() + soft
        feature_mask = gates.repeat_interleave(self.group_size, dim=-1)
        return feature_mask, gates


class TSNCore(nn.Module):
    """Local anomaly/criticality estimator; no network or external service is used."""
    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.net = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Stable local features: RMS, max-absolute activation, standard deviation, mean absolute.
        feats = torch.stack((
            x.square().mean(-1).sqrt(),
            x.abs().amax(-1),
            x.std(-1, unbiased=False),
            x.abs().mean(-1),
        ), dim=-1)
        return torch.sigmoid(self.net(self.norm(feats))).squeeze(-1)


class MobileSandbox(nn.Module):
    """Non-blocking local isolation: sanitize non-finite values and bound extreme activations."""
    def __init__(self, max_rms: float = 12.0):
        super().__init__()
        self.max_rms = float(max_rms)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        finite = torch.isfinite(x).all(dim=-1)
        clean = torch.nan_to_num(x, nan=0.0, posinf=self.max_rms, neginf=-self.max_rms)
        rms = clean.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        scale = (self.max_rms / rms).clamp(max=1.0)
        return clean * scale, (~finite) | (rms.squeeze(-1) > self.max_rms)


class Phase0Verifier(nn.Module):
    """Second-pass contextual verification; suspicious rows request exact attention fallback."""
    def __init__(self, max_rms: float = 10.0):
        super().__init__()
        self.max_rms = float(max_rms)

    def forward(self, x: torch.Tensor, tsn_risk: torch.Tensor) -> torch.Tensor:
        finite = torch.isfinite(x).all(dim=-1)
        rms = torch.nan_to_num(x).square().mean(dim=-1).sqrt()
        return (~finite) | (rms > self.max_rms) | (tsn_risk > 0.92)


class COFLifecycle(nn.Module):
    """COF building-block lifecycle: dynamically gates local/global/temporal/CRC components."""
    def __init__(self, d_model: int):
        super().__init__()
        self.gate = nn.Linear(d_model, 4)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.gate(x))


class ADNEmbComAuditor(nn.Module):
    """ADN_emb_com integrity auditor.

    Checks active K/V tensors, projection parameter manifests, finite weights,
    temporal drift, subspace coherence and normalized reconstruction loss.
    Projection hashes are frozen when the containing model enters eval mode;
    training mode deliberately refreshes them only when eval() is called.
    """
    def __init__(self, max_rms: float = 20.0, max_relative_drift: float = 8.0,
                 max_lrec: float = 0.12):
        super().__init__()
        self.max_rms = float(max_rms)
        self.max_relative_drift = float(max_relative_drift)
        self.max_lrec = float(max_lrec)
        self._k_projection_ref = None
        self._v_projection_ref = None
        self._projection_manifest = None
        self.last_reconstruction_diagnostics = {}

    @staticmethod
    def _module_sha256(module: nn.Module) -> str:
        digest = hashlib.sha256()
        state = list(module.named_parameters()) + list(module.named_buffers())
        for name, tensor in sorted(state, key=lambda item: item[0]):
            value = tensor.detach().contiguous().cpu()
            digest.update(name.encode("utf-8"))
            digest.update(str(tuple(value.shape)).encode("ascii"))
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(value.numpy().tobytes())
        return digest.hexdigest()

    def bind_projection_modules(self, k_projection: nn.Module, v_projection: nn.Module) -> dict:
        self._k_projection_ref = weakref.ref(k_projection)
        self._v_projection_ref = weakref.ref(v_projection)
        manifest = {
            "schema": "ARCH_ADN_PROJECTION_MANIFEST_V1",
            "k_sha256": self._module_sha256(k_projection),
            "v_sha256": self._module_sha256(v_projection),
        }
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
        self._projection_manifest = manifest
        return dict(manifest)

    def verify_projection_manifest(self) -> tuple[bool, dict]:
        if self._projection_manifest is None:
            return False, {"reason": "projection_manifest_not_bound"}
        k_module = self._k_projection_ref() if self._k_projection_ref else None
        v_module = self._v_projection_ref() if self._v_projection_ref else None
        if k_module is None or v_module is None:
            return False, {"reason": "projection_module_unavailable"}
        try:
            k_hash = self._module_sha256(k_module)
            v_hash = self._module_sha256(v_module)
            weights_finite = all(torch.isfinite(p).all().item()
                                 for module in (k_module, v_module)
                                 for p in module.parameters())
            valid = (weights_finite and
                     k_hash == self._projection_manifest["k_sha256"] and
                     v_hash == self._projection_manifest["v_sha256"])
            return bool(valid), {
                "weights_finite": bool(weights_finite),
                "k_sha256": k_hash,
                "v_sha256": v_hash,
                "expected_k_sha256": self._projection_manifest["k_sha256"],
                "expected_v_sha256": self._projection_manifest["v_sha256"],
                "manifest_sha256": self._projection_manifest["manifest_sha256"],
            }
        except Exception as exc:
            return False, {"reason": f"projection_audit_error:{type(exc).__name__}"}

    def audit_reconstruction(self, original: torch.Tensor,
                             reconstructed: torch.Tensor) -> torch.Tensor:
        if original.shape != reconstructed.shape:
            raise ValueError("ADN reconstruction audit requires identical tensor shapes")
        error = (original.float() - reconstructed.float()).square().mean(dim=-1)
        reference = original.float().square().mean(dim=-1).clamp_min(1e-8)
        lrec = (error / reference).sqrt()
        self.last_reconstruction_diagnostics = {
            "lrec_max": float(lrec.detach().max().cpu()),
            "lrec_mean": float(lrec.detach().mean().cpu()),
            "lrec_threshold": self.max_lrec,
            "lrec_valid": bool(torch.isfinite(lrec).all() and (lrec <= self.max_lrec).all()),
        }
        return lrec

    def forward(self, k: torch.Tensor, v: torch.Tensor, gate: torch.Tensor | None = None,
                subspace_gates: torch.Tensor | None = None) -> torch.Tensor:
        if k.shape != v.shape or k.ndim != 3:
            raise ValueError("ADNEmbComAuditor expects K/V tensors with identical [B,T,D] shapes")
        manifest_valid, manifest_details = (
            self.verify_projection_manifest() if not self.training else (True, {"training_mode": True})
        )
        safe_k, safe_v = torch.nan_to_num(k), torch.nan_to_num(v)
        finite = torch.isfinite(k).all(dim=-1) & torch.isfinite(v).all(dim=-1)
        if gate is None:
            active = torch.ones_like(finite)
            gate_alarm = torch.zeros_like(finite)
        else:
            if gate.shape != (*k.shape[:2], 1):
                raise ValueError("gate must be [B,T,1]")
            active = gate.squeeze(-1) > 0.5
            gate_alarm = ~torch.isfinite(gate.squeeze(-1))
        krms = safe_k.square().mean(dim=-1).sqrt()
        vrms = safe_v.square().mean(dim=-1).sqrt()
        nonfinite_alarm = active & ~finite
        overactivation_alarm = active & ((krms >= self.max_rms) | (vrms >= self.max_rms))
        drift_alarm = torch.zeros_like(active)
        relative_drift = torch.zeros_like(krms)
        if k.size(1) > 1:
            # Compare each active key with its nearest preceding active key. Gated-out
            # zero rows are skipped and therefore cannot create artificial drift alarms.
            positions = torch.arange(k.size(1), device=k.device).view(1, -1).expand(k.size(0), -1)
            last_active = torch.where(active, positions, torch.full_like(positions, -1)).cummax(dim=1).values
            previous = torch.cat((torch.full_like(last_active[:, :1], -1),
                                  last_active[:, :-1]), dim=1)
            has_previous = active & (previous >= 0)
            previous_index = previous.clamp_min(0)
            prev_k = torch.gather(safe_k, 1, previous_index.unsqueeze(-1).expand_as(safe_k))
            prev_v = torch.gather(safe_v, 1, previous_index.unsqueeze(-1).expand_as(safe_v))
            dk = torch.linalg.vector_norm(safe_k - prev_k, dim=-1)
            dv = torch.linalg.vector_norm(safe_v - prev_v, dim=-1)
            reference = torch.gather(krms + vrms, 1, previous_index).clamp_min(1e-4)
            relative_drift = torch.maximum(dk, dv) / reference
            drift_alarm = has_previous & (relative_drift > self.max_relative_drift)
        subspace_alarm = torch.zeros_like(active)
        if subspace_gates is not None:
            if subspace_gates.shape[:2] != k.shape[:2]:
                raise ValueError("subspace_gates must align with K/V token dimensions")
            sg_finite = torch.isfinite(subspace_gates).all(dim=-1)
            sg_active = (subspace_gates > 0.5).sum(dim=-1) >= 1
            subspace_alarm = active & (~sg_finite | ~sg_active)
        projection_alarm = torch.full_like(active, not manifest_valid) & active
        alarm = (gate_alarm | nonfinite_alarm | overactivation_alarm | drift_alarm
                 | subspace_alarm | projection_alarm)
        self.last_diagnostics = {
            "active_keys": active.detach(),
            "nonfinite_alarm": nonfinite_alarm.detach(),
            "overactivation_alarm": overactivation_alarm.detach(),
            "drift_alarm": drift_alarm.detach(),
            "gate_alarm": gate_alarm.detach(),
            "subspace_alarm": subspace_alarm.detach(),
            "relative_drift": relative_drift.detach(),
            "projection_manifest_alarm": projection_alarm.detach(),
            "projection_manifest_valid": bool(manifest_valid),
            "projection_manifest": manifest_details,
        }
        return alarm



class ImmunityPolicy(nn.Module):
    """NUCLEUS immune policy turns verified risk into a dynamic beam and runtime response."""
    def __init__(self, min_beam: int = 2, max_beam: int = 8):
        super().__init__()
        self.min_beam, self.max_beam = int(min_beam), int(max_beam)

    def beam_size(self, risk: torch.Tensor, integrity_alarm: torch.Tensor,
                  available: int) -> torch.Tensor:
        adjusted = torch.maximum(risk, integrity_alarm.to(risk.dtype))
        sizes = self.min_beam + torch.floor(adjusted * (self.max_beam - self.min_beam)).long()
        return sizes.clamp(min=1, max=max(1, min(self.max_beam, int(available))))

    def audit_beam(self, sizes: torch.Tensor, available: int) -> torch.Tensor:
        invalid = (~torch.isfinite(sizes.to(torch.float32))) | (sizes < 1) | (sizes > int(available))
        return invalid

    def memory_budget_alarm(self, plan) -> bool:
        return bool(plan is not None and getattr(plan, "mode", "") == "memory_bounded")


@dataclass
class NucleusSignals:
    hidden: torch.Tensor
    risk: torch.Tensor
    force_fallback: torch.Tensor
    quarantine: torch.Tensor
    cof_gates: torch.Tensor
    integrity_alarm: torch.Tensor


class NucleusImmuneStack(nn.Module):
    """Six active ARCH immune modules called on every attention layer and inference step."""
    def __init__(self, d_model: int, max_rms: float = 12.0, min_beam: int = 2,
                 max_beam: int = 8, layer_id: int = 0):
        super().__init__()
        self.tsn_core = TSNCore(d_model)
        self.mobile_sandbox = MobileSandbox(max_rms=max_rms)
        self.phase0 = Phase0Verifier(max_rms=max_rms * 0.9)
        self.cof = COFLifecycle(d_model)
        self.adn_emb_com_auditor = ADNEmbComAuditor(max_rms=max_rms * 1.7)
        self.immunity_policy = ImmunityPolicy(min_beam=min_beam, max_beam=max_beam)
        # Non-parameter security supervisor: Ed25519 PoO, replay protection,
        # local Phase-0 cohort, COF lifecycle and HLCTC policy manifest.
        self.security = NUCLEUSRuntimeSupervisor(layer_id=layer_id)

    def inspect(self, x: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                gate: torch.Tensor | None = None) -> NucleusSignals:
        risk = self.tsn_core(x)
        safe, quarantine = self.mobile_sandbox(x)
        phase0 = self.phase0(x, risk)
        integrity = self.adn_emb_com_auditor(k, v, gate)
        # A damaged key/value row is quarantined; Phase-0 also escalates attention fallback.
        key_alarm = integrity.any(dim=-1, keepdim=True).expand_as(risk)
        force = phase0 | key_alarm | quarantine
        cof = self.cof(safe)
        return NucleusSignals(safe, risk, force, quarantine, cof, key_alarm)
