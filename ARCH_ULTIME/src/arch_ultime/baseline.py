from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, mlp_ratio: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * mlp_ratio)
        self.fc2 = nn.Linear(d_model * mlp_ratio, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (d ** 0.5)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        a = torch.softmax(scores, dim=-1)
        x = x + self.proj(torch.matmul(a, v))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class TransformerBaseline(nn.Module):
    def __init__(self, vocab_size: int = 259, d_model: int = 48, n_layers: int = 1, max_seq_len: int = 96):
        super().__init__()
        self.vocab_size, self.d_model, self.max_seq_len = vocab_size, d_model, max_seq_len
        self.token = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        b, t = ids.shape
        if t > self.max_seq_len:
            raise ValueError("sequence exceeds context")
        x = self.token(ids) + self.pos(torch.arange(t, device=ids.device)).unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int = 120, temperature: float = 0.8,
                 top_p: float = 0.9, repetition_penalty: float = 1.08, seed: int = 1234,
                 device: str | torch.device = "cpu") -> list[int]:
        self.eval(); gen = torch.Generator(device=device); gen.manual_seed(seed)
        out = list(prompt_ids)
        if not out:
            out = [257]
        for _ in range(max_new_tokens):
            logits = self(torch.tensor([out[-self.max_seq_len:]], device=device))[0, -1].float()
            if repetition_penalty > 1:
                for token_id in set(out[-128:]):
                    logits[token_id] = logits[token_id] / repetition_penalty if logits[token_id] > 0 else logits[token_id] * repetition_penalty
            if temperature <= 0:
                nxt = int(logits.argmax())
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                vals, inds = torch.sort(probs, descending=True)
                cum = torch.cumsum(vals, dim=-1)
                vals[cum - vals >= top_p] = 0
                vals = vals / vals.sum().clamp_min(1e-12)
                nxt = int(inds[torch.multinomial(vals, 1, generator=gen)].item())
            out.append(nxt)
        return out[len(prompt_ids):]
