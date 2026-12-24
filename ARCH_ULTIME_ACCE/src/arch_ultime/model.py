from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .attention import AttentionRevers, LoRALinear
from .acce import ACCEViewAttention
from .tokenizer import ByteTokenizer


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
    """Four distinct input views; each is projected before masked fusion."""
    def __init__(self, d_model: int, max_seq_len: int):
        super().__init__()
        d_char, d_st, d_emb, d_hme = 24, 12, 24, d_model
        self.char = nn.Embedding(ByteTokenizer.VOCAB_SIZE, d_char)
        self.st = nn.Embedding(6, d_st)
        self.emb = nn.Embedding(ByteTokenizer.VOCAB_SIZE, d_emb)
        self.proj_char = nn.Linear(d_char, d_model)
        self.proj_st = nn.Linear(d_st, d_model)
        self.proj_emb = nn.Linear(d_emb, d_model)
        self.hme_short = nn.Conv1d(d_model, d_model, kernel_size=3)
        self.hme_long = nn.Conv1d(d_model, d_model, kernel_size=7)
        self.pos = nn.Embedding(max_seq_len, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.max_seq_len = max_seq_len

    def forward_with_views(self, ids: torch.Tensor, view_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        b, t = ids.shape
        if t > self.max_seq_len:
            raise ValueError(f"séquence {t} > contexte configuré {self.max_seq_len}")
        char = self.proj_char(self.char(ids))
        st = self.proj_st(self.st(token_type_ids(ids)))
        emb = self.proj_emb(self.emb(ids))
        # Causal multi-scale HME, with left-only padding (no future leakage).
        base = emb.transpose(1, 2)
        short = self.hme_short(F.pad(base, (2, 0))).transpose(1, 2)
        long = self.hme_long(F.pad(base, (6, 0))).transpose(1, 2)
        hme = (short + long) * 0.5
        if view_mask is None:
            mask = torch.ones((b, t, 4, 1), dtype=char.dtype, device=ids.device)
        else:
            if view_mask.shape != (b, t, 4):
                raise ValueError("view_mask doit être de forme [batch, temps, 4]")
            mask = view_mask.to(device=ids.device, dtype=char.dtype).unsqueeze(-1).clamp(0.0, 1.0)
        views_raw = torch.stack((char, st, emb, hme), dim=2)
        fused = (views_raw * mask).sum(dim=2) / mask.sum(dim=2).clamp_min(1.0)
        pos_ids = torch.arange(t, device=ids.device)
        pos = self.pos(pos_ids).unsqueeze(0)
        fused_out = self.norm(fused + pos)
        views = self.norm(views_raw + pos.unsqueeze(2))
        return fused_out, views

    def forward(self, ids: torch.Tensor, view_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_with_views(ids, view_mask)[0]


class ARCHBlock(nn.Module):
    def __init__(self, d_model: int, window: int, top_k: int, lora_rank: int,
                 route_low_threshold: float = 0.20, route_high_threshold: float = 0.70,
                 ambiguity_margin: float = 0.002, mlp_ratio: int = 3,
                 attention_mode: str = "revers", acce_base: str = "emb"):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attention_mode = attention_mode
        if attention_mode == "revers":
            self.attn = AttentionRevers(d_model, window=window, top_k=top_k, lora_rank=lora_rank,
                route_low_threshold=route_low_threshold, route_high_threshold=route_high_threshold,
                ambiguity_margin=ambiguity_margin)
        elif attention_mode == "acce_c":
            base_index = {"st": 1, "emb": 2}.get(acce_base)
            if base_index is None:
                raise ValueError("acce_base must be 'st' or 'emb'")
            self.attn = ACCEViewAttention(d_model, base_index=base_index, n_heads=4, rank=8,
                route_low_threshold=route_low_threshold, route_high_threshold=route_high_threshold,
                lora_rank=lora_rank)
        else:
            raise ValueError(f"unknown attention_mode: {attention_mode}")
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = LoRALinear(d_model, d_model * mlp_ratio, lora_rank)
        self.fc2 = LoRALinear(d_model * mlp_ratio, d_model, lora_rank)

    def forward(self, x: torch.Tensor, views: torch.Tensor | None = None) -> torch.Tensor:
        if self.attention_mode == "revers":
            x = x + self.attn(self.ln1(x))
        else:
            if views is None:
                raise ValueError("ACCE attention requires input views")
            x = x + self.attn(self.ln1(x), views)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


def set_lora_only_trainable(model: nn.Module) -> None:
    """Freeze base weights and train only low-rank adapter matrices (post-pretraining use)."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad = ("lora_A" in name or "lora_B" in name)


class ARCHS(nn.Module):
    """Specialized neural executor (ARCH_S)."""
    def __init__(self, vocab_size: int = 259, d_model: int = 48, n_layers: int = 2,
                 max_seq_len: int = 96, window: int = 24, top_k: int = 6,
                 lora_rank: int = 2, route_low_threshold: float = 0.20, route_high_threshold: float = 0.70,
                 ambiguity_margin: float = 0.002, attention_mode: str = "revers", acce_base: str = "emb"):
        super().__init__()
        self.vocab_size, self.d_model, self.max_seq_len = vocab_size, d_model, max_seq_len
        self.embedding = TypedEmbedding(d_model, max_seq_len)
        self.attention_mode = attention_mode
        self.blocks = nn.ModuleList([ARCHBlock(d_model, window, top_k, lora_rank, route_low_threshold,
            route_high_threshold, ambiguity_margin, attention_mode=attention_mode, acce_base=acce_base)
            for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x, views = self.embedding.forward_with_views(ids)
        for block in self.blocks:
            x = block(x, views)
        return self.lm_head(self.final_norm(x))

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int = 120, temperature: float = 0.8,
                 top_p: float = 0.90, repetition_penalty: float = 1.08, seed: int = 1234,
                 device: str | torch.device = "cpu") -> list[int]:
        if not prompt_ids:
            prompt_ids = [ByteTokenizer.BOS]
        self.eval()
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        out = list(prompt_ids)
        for _ in range(max_new_tokens):
            ctx = out[-self.max_seq_len:]
            x = torch.tensor([ctx], dtype=torch.long, device=device)
            logits = self(x)[0, -1].float()
            if repetition_penalty > 1.0:
                unique = set(out[-128:])
                for token_id in unique:
                    if 0 <= token_id < logits.numel():
                        logits[token_id] = logits[token_id] / repetition_penalty if logits[token_id] > 0 else logits[token_id] * repetition_penalty
            if temperature <= 0:
                nxt = int(torch.argmax(logits).item())
            else:
                logits = logits / temperature
                probs = torch.softmax(logits, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative - sorted_probs >= top_p
                sorted_probs[remove] = 0
                sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
                choice = torch.multinomial(sorted_probs, 1, generator=gen)
                nxt = int(sorted_idx[choice].item())
            out.append(nxt)
        return out[len(prompt_ids):]


class ARCHModel(nn.Module):
    """ARCH_ULTIME language-model core; ARCH_N wrapper is in orchestration.py."""
    def __init__(self, **kwargs):
        super().__init__()
        self.core = ARCHS(**kwargs)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.core(ids)

    def generate(self, *args, **kwargs):
        return self.core.generate(*args, **kwargs)
