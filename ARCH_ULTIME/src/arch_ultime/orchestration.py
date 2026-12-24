from __future__ import annotations

import hashlib
import torch

from .governance import HLCTC, NUCLEUS6
from .memory import MPSADNCache, MPSADNCodec
from .tokenizer import ByteTokenizer


class ARCHN:
    """ARCH_N orchestration: authorize, route, invoke ARCH_S, cache and audit."""
    def __init__(self, model, tokenizer: ByteTokenizer | None = None, memory: MPSADNCache | None = None,
                 nucleus: NUCLEUS6 | None = None, principal: str = "local"):
        self.model = model
        self.tokenizer = tokenizer or ByteTokenizer()
        self.memory = memory or MPSADNCache(codec=MPSADNCodec(tolerance=0.0))
        self.nucleus = nucleus or NUCLEUS6()
        self.principal = principal
        self.hltc = getattr(self.model.core.blocks[0].attn, "router", HLCTC()) if getattr(self.model.core, "blocks", None) else HLCTC()

    @torch.no_grad()
    def respond(self, prompt: str, max_new_tokens: int = 120, temperature: float = 0.8,
                top_p: float = 0.9, request_id: str = "request-1", seed: int = 1234,
                device: str = "cpu") -> dict:
        self.nucleus.authorize(request_id, self.principal)
        # VPU applies the bounded CPU thread policy at the orchestration boundary.
        if hasattr(getattr(self.model, "core", None), "vpu"):
            self.model.core.vpu.apply_cpu_policy(device)
        prompt_ids = self.tokenizer.encode(prompt, add_bos=True)
        cache_key = hashlib.sha256((prompt + f"|{max_new_tokens}|{temperature}|{top_p}|{seed}").encode("utf-8")).hexdigest()
        cached = self.memory.get(cache_key, principal=self.principal) if temperature <= 0 else None
        if cached is not None:
            new_ids = [int(x) for x in cached.flatten().tolist()]
            cache_hit = True
        else:
            new_ids = self.model.generate(prompt_ids, max_new_tokens=max_new_tokens,
                                          temperature=temperature, top_p=top_p,
                                          seed=seed, device=device)
            cache_hit = False
            if temperature <= 0:
                self.memory.put(cache_key, torch.tensor(new_ids, dtype=torch.float32), principal=self.principal)
        response = self.tokenizer.decode(new_ids)
        # HLCTC reports the route of the latest generated context. Attention-Revers
        # already used the same thresholds to switch uncertain queries to exact prefix attention.
        route_means = [m.attn.last_metrics.get("mean_confidence", 0.5) for m in getattr(self.model.core, "blocks", [])]
        mean_conf = sum(route_means) / max(1, len(route_means))
        route_level = int(self.hltc.route(torch.tensor([mean_conf]))[0].item())
        digest = self.nucleus.record("inference", request_id, {
            "principal": self.principal, "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "response_sha256": hashlib.sha256(response.encode("utf-8")).hexdigest(),
            "max_new_tokens": max_new_tokens, "temperature": temperature,
            "cache_hit": cache_hit, "hltc_route": route_level,
            "attention_metrics": [dict(m.attn.last_metrics) for m in getattr(self.model.core, "blocks", [])],
            "vpu_mode": getattr(getattr(self.model.core, "vpu", None), "last_plan", None).mode if getattr(getattr(self.model.core, "vpu", None), "last_plan", None) else "unplanned",
        })
        return {"request_id": request_id, "prompt": prompt, "response": response,
                "cache_hit": cache_hit, "audit_hash": digest, "route": route_level}
