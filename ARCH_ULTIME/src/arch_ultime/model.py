from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .attention import AttentionRevers, LoRALinear, sparse_project, keep_first_key
from .tokenizer import ByteTokenizer
from .hme import HMEComposer
from .adaptive import DynamicKeyGate
from .cache import ARCHKVCache
from .vpu import VirtualProcessingUnit


def token_type_ids(ids: torch.Tensor) -> torch.Tensor:
    # 0 letters/non-ASCII; 1 whitespace; 2 digits; 3 punctuation; 4 controls; 5 PAD/BOS/EOS.
    is_special = ids >= 256
    is_space = (ids == 9) | (ids == 10) | (ids == 13) | (ids == 32)
    is_digit = (ids >= 48) & (ids <= 57)
    is_alpha = ((ids >= 65) & (ids <= 90)) | ((ids >= 97) & (ids <= 122)) | (ids >= 128)
    is_control = (ids < 32) & (~is_space)
    out = torch.full_like(ids, 3)
    out = torch.where(is_alpha, torch.zeros_like(out), out)
    out = torch.where(is_space, torch.ones_like(out), out)
    out = torch.where(is_digit, torch.full_like(out, 2), out)
    out = torch.where(is_control, torch.full_like(out, 4), out)
    out = torch.where(is_special, torch.full_like(out, 5), out)
    return out


class TypedEmbedding(nn.Module):
    """Four-view input space with dynamic HME materialization and SHMEF hierarchy."""
    def __init__(self, d_model: int, max_seq_len: int):
        super().__init__()
        d_char, d_st, d_emb = 24, 12, 24
        self.char = nn.Embedding(ByteTokenizer.VOCAB_SIZE, d_char)
        self.st = nn.Embedding(6, d_st)
        self.emb = nn.Embedding(ByteTokenizer.VOCAB_SIZE, d_emb)
        self.proj_char = nn.Linear(d_char, d_model)
        self.proj_st = nn.Linear(d_st, d_model)
        self.proj_emb = nn.Linear(d_emb, d_model)
        # Keep the original causal HME filters and add learned HME/SHMEF materialization.
        self.hme_short = nn.Conv1d(d_model, d_model, kernel_size=3)
        self.hme_long = nn.Conv1d(d_model, d_model, kernel_size=7)
        self.hme_composer = HMEComposer(d_model)
        self.hme_materialization_scale = nn.Parameter(torch.tensor(0.15))
        self.pos = nn.Embedding(max_seq_len, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.max_seq_len = max_seq_len

    def forward(self, ids: torch.Tensor, view_mask: torch.Tensor | None = None,
                position_offset: int = 0) -> torch.Tensor:
        b, t = ids.shape
        if t > self.max_seq_len:
            raise ValueError(f"séquence {t} > contexte configuré {self.max_seq_len}")
        char = self.proj_char(self.char(ids))
        st = self.proj_st(self.st(token_type_ids(ids)))
        emb = self.proj_emb(self.emb(ids))
        # Causal multiscale HME filters: left padding only.
        base = emb.transpose(1, 2)
        short = self.hme_short(F.pad(base, (2, 0))).transpose(1, 2)
        long = self.hme_long(F.pad(base, (6, 0))).transpose(1, 2)
        dynamic_hme = self.hme_composer(emb)
        hme = (short + long) * 0.5 + self.hme_materialization_scale * dynamic_hme
        if view_mask is None:
            mask = torch.ones((b, t, 4, 1), dtype=char.dtype, device=ids.device)
        else:
            if view_mask.shape != (b, t, 4):
                raise ValueError("view_mask doit être de forme [batch, temps, 4]")
            mask = view_mask.to(device=ids.device, dtype=char.dtype).unsqueeze(-1).clamp(0.0, 1.0)
        views = torch.stack((char, st, emb, hme), dim=2)
        fused = (views * mask).sum(dim=2) / mask.sum(dim=2).clamp_min(1.0)
        pos_ids = (torch.arange(t, device=ids.device) + int(position_offset)) % self.max_seq_len
        return self.norm(fused + self.pos(pos_ids).unsqueeze(0))


class ARCHBlock(nn.Module):
    def __init__(self, d_model: int, window: int, top_k: int, lora_rank: int,
                 route_low_threshold: float = 0.20, route_high_threshold: float = 0.70,
                 ambiguity_margin: float = 0.002, confidence_threshold: float = 0.85,
                 key_gate_threshold: float = 0.50, mlp_ratio: int = 3,
                 layer_id: int = 0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = AttentionRevers(
            d_model, window=window, top_k=top_k, lora_rank=lora_rank,
            route_low_threshold=route_low_threshold, route_high_threshold=route_high_threshold,
            ambiguity_margin=ambiguity_margin, confidence_threshold=confidence_threshold,
            key_gate_threshold=key_gate_threshold, layer_id=layer_id)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = LoRALinear(d_model, d_model * mlp_ratio, lora_rank)
        self.fc2 = LoRALinear(d_model * mlp_ratio, d_model, lora_rank)

    def forward(self, x: torch.Tensor, shared_k: torch.Tensor | None = None,
                shared_v: torch.Tensor | None = None, shared_gate: torch.Tensor | None = None,
                plan=None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), shared_k, shared_v, shared_gate, plan)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x

    def forward_step(self, x: torch.Tensor, cache, shared_cache, plan=None) -> torch.Tensor:
        x = x + self.attn.forward_step(self.ln1(x), cache, shared_cache, plan=plan)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


def set_lora_only_trainable(model: nn.Module) -> None:
    """Freeze base weights and train only low-rank adapter matrices (post-pretraining use)."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad = ("lora_A" in name or "lora_B" in name)


class ARCHS(nn.Module):
    """ARCH_S executor with a shared KV encoder reused by all attention layers."""
    def __init__(self, vocab_size: int = 259, d_model: int = 48, n_layers: int = 2,
                 max_seq_len: int = 96, window: int = 24, top_k: int = 6,
                 lora_rank: int = 2, route_low_threshold: float = 0.20,
                 route_high_threshold: float = 0.70, ambiguity_margin: float = 0.002,
                 confidence_threshold: float = 0.85,
                 confidence_thresholds: list[float] | None = None,
                 vpu_max_cpu_threads: int = 1,
                 key_gate_thresholds: list[float] | None = None):
        super().__init__()
        self.vocab_size, self.d_model, self.max_seq_len = vocab_size, d_model, max_seq_len
        self.embedding = TypedEmbedding(d_model, max_seq_len)
        self.shared_key_gate = DynamicKeyGate(d_model)
        self.shared_kv_projector = nn.Linear(d_model, 2 * d_model)
        thresholds = list(key_gate_thresholds or [0.50] * n_layers)
        if len(thresholds) != n_layers or any(not 0.0 < float(t) < 1.0 for t in thresholds):
            raise ValueError("key_gate_thresholds must contain one probability threshold per layer")
        self.key_gate_thresholds = [float(t) for t in thresholds]
        risk_thresholds = list(confidence_thresholds or [confidence_threshold] * n_layers)
        if len(risk_thresholds) != n_layers or any(not 0.0 < float(t) < 1.0 for t in risk_thresholds):
            raise ValueError("confidence_thresholds must contain one probability threshold per layer")
        self.confidence_thresholds = [float(t) for t in risk_thresholds]
        self.blocks = nn.ModuleList([
            ARCHBlock(d_model, window, top_k, lora_rank, route_low_threshold,
                      route_high_threshold, ambiguity_margin, self.confidence_thresholds[idx],
                      key_gate_threshold=self.key_gate_thresholds[idx], layer_id=idx)
            for idx in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        self.vpu = VirtualProcessingUnit(max_cpu_threads=vpu_max_cpu_threads)

    def _plan(self, batch: int, sequence: int, device: torch.device):
        return self.vpu.plan(batch, sequence, self.d_model, len(self.blocks), device)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(ids)
        plan = self._plan(ids.size(0), ids.size(1), ids.device)
        shared_gate, shared_probability = self.shared_key_gate(x)
        shared_gate = keep_first_key(shared_gate)
        shared_kv, shared_projected = sparse_project(self.shared_kv_projector, x, shared_gate)
        shared_k, shared_v = shared_kv.chunk(2, dim=-1)
        for block in self.blocks:
            x = block(x, shared_k, shared_v, shared_gate, plan)
        self.last_runtime_metrics = {
            "shared_kv_projection_tokens": float(shared_projected),
            "shared_kv_total_tokens": float(ids.size(0) * ids.size(1)),
            "shared_kv_projected_fraction": float(shared_projected / max(1, ids.size(0) * ids.size(1))),
            "shared_kv_projected_once_before_layers": 1.0,
            "shared_kv_reused_by_layers": float(len(self.blocks)),
        }
        return self.lm_head(self.final_norm(x))

    def forward_step(self, context_ids: torch.Tensor, cache: ARCHKVCache) -> torch.Tensor:
        """Process only the newest token while reusing every prior shared/layer K/V."""
        if context_ids.ndim != 2 or context_ids.size(0) != 1:
            raise ValueError("forward_step currently requires context_ids [1, sequence]")
        if context_ids.size(1) > self.max_seq_len:
            context_ids = context_ids[:, -self.max_seq_len:]
        if cache.length >= self.max_seq_len:
            # Absolute position embeddings require a cache rebase when the sliding
            # context window advances. Rebuild the bounded cache on the exact
            # current context so cached K/V and a full-window forward stay equivalent.
            cache.clear()
            rebased_logits = None
            for end in range(1, context_ids.size(1) + 1):
                rebased_logits = self.forward_step(context_ids[:, :end], cache)
            if rebased_logits is None:
                raise RuntimeError("cannot rebuild KV cache from an empty context")
            return rebased_logits
        position_offset = cache.processed_tokens - (context_ids.size(1) - 1)
        embedded = self.embedding(context_ids, position_offset=position_offset)
        x = embedded[:, -1:, :]
        shared_gate, shared_probability = self.shared_key_gate(x)
        if cache.shared.length == 0 or not bool((cache.shared.gate > 0.5).any()):
            shared_gate = torch.ones_like(shared_gate)
        shared_kv, shared_projected = sparse_project(self.shared_kv_projector, x, shared_gate)
        shared_k, shared_v = shared_kv.chunk(2, dim=-1)
        cache.shared.append(shared_k, shared_v, shared_gate)
        plan = self._plan(1, context_ids.size(1), context_ids.device)
        for idx, block in enumerate(self.blocks):
            x = block.forward_step(x, cache.layers[idx], cache.shared, plan)
        cache.processed_tokens += 1
        self.last_runtime_metrics = {
            "shared_kv_projection_tokens": float(shared_projected),
            "shared_kv_total_tokens": 1.0,
            "shared_kv_projected_fraction": float(shared_projected),
            "shared_kv_projected_once_before_layers": 1.0,
            "shared_kv_reused_by_layers": float(len(self.blocks)),
        }
        return self.lm_head(self.final_norm(x))[:, -1, :]

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int = 120, temperature: float = 0.8,
                 top_p: float = 0.90, repetition_penalty: float = 1.08, seed: int = 1234,
                 device: str | torch.device = "cpu") -> list[int]:
        if not prompt_ids:
            prompt_ids = [ByteTokenizer.BOS]
        self.eval()
        cache = ARCHKVCache.create(len(self.blocks))
        out = list(prompt_ids)
        logits = None
        # Prefill sequentially once; each token's local/shared K/V is projected once and retained.
        for i in range(len(out)):
            context = out[max(0, i - self.max_seq_len + 1):i + 1]
            ids = torch.tensor([context], dtype=torch.long, device=device)
            logits = self.forward_step(ids, cache)
        generated: list[int] = []
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        for step in range(max_new_tokens):
            if repetition_penalty > 1.0:
                logits = logits.clone()
                for token_id in set(out[-128:]):
                    if 0 <= token_id < logits.size(-1):
                        logits[0, token_id] = (logits[0, token_id] / repetition_penalty
                                               if logits[0, token_id] > 0
                                               else logits[0, token_id] * repetition_penalty)
            if temperature <= 0:
                nxt = int(torch.argmax(logits[0]).item())
            else:
                probs = torch.softmax(logits[0].float() / temperature, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative - sorted_probs >= top_p
                sorted_probs[remove] = 0
                sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
                nxt = int(sorted_idx[torch.multinomial(sorted_probs, 1, generator=gen)].item())
            generated.append(nxt)
            out.append(nxt)
            if step + 1 < max_new_tokens:
                context = out[-self.max_seq_len:]
                ids = torch.tensor([context], dtype=torch.long, device=device)
                logits = self.forward_step(ids, cache)
        return generated


class ARCHModel(nn.Module):
    """ARCH_ULTIME neural core; orchestration wrapper remains in orchestration.py."""
    def __init__(self, **kwargs):
        super().__init__()
        self.core = ARCHS(**kwargs)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.core(ids)

    def generate(self, *args, **kwargs):
        return self.core.generate(*args, **kwargs)
