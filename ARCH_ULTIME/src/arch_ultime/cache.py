from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class AttentionKVCache:
    key: torch.Tensor | None = None
    value: torch.Tensor | None = None
    gate: torch.Tensor | None = None
    position: torch.Tensor | None = None
    tension: torch.Tensor | None = None
    signature: torch.Tensor | None = None
    heat: torch.Tensor | None = None
    subspace_gates: torch.Tensor | None = None
    crc_sum: torch.Tensor | None = None
    crc_weight: torch.Tensor | None = None

    @property
    def length(self) -> int:
        return 0 if self.key is None else int(self.key.size(1))

    def append(self, key: torch.Tensor, value: torch.Tensor, gate: torch.Tensor,
               cord_state, subspace_gates: torch.Tensor | None = None) -> None:
        if self.key is None:
            self.key, self.value, self.gate = key, value, gate
            self.position = cord_state.position
            self.tension = cord_state.tension
            self.signature = cord_state.signature
            self.heat = cord_state.heat
            self.subspace_gates = subspace_gates
        else:
            self.key = torch.cat((self.key, key), dim=1)
            self.value = torch.cat((self.value, value), dim=1)
            self.gate = torch.cat((self.gate, gate), dim=1)
            self.position = torch.cat((self.position, cord_state.position), dim=1)
            self.tension = torch.cat((self.tension, cord_state.tension), dim=1)
            self.signature = torch.cat((self.signature, cord_state.signature), dim=1)
            self.heat = torch.cat((self.heat, cord_state.heat), dim=1)
            if subspace_gates is not None:
                if self.subspace_gates is None:
                    self.subspace_gates = torch.zeros(
                        (self.key.size(0), self.key.size(1) - 1, subspace_gates.size(-1)),
                        dtype=subspace_gates.dtype, device=subspace_gates.device)
                self.subspace_gates = torch.cat((self.subspace_gates, subspace_gates), dim=1)

    def trim_left(self, count: int = 1) -> None:
        if self.key is None:
            return
        count = min(int(count), self.length)
        self.key = self.key[:, count:]
        self.value = self.value[:, count:]
        self.gate = self.gate[:, count:]
        self.position = self.position[:, count:]
        self.tension = self.tension[:, count:]
        self.signature = self.signature[:, count:]
        self.heat = self.heat[:, count:]
        if self.subspace_gates is not None:
            self.subspace_gates = self.subspace_gates[:, count:]

    def append_crc(self, attended: torch.Tensor, confidence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        contribution = attended * confidence
        if self.crc_sum is None:
            self.crc_sum = contribution
            self.crc_weight = confidence
        else:
            self.crc_sum = self.crc_sum + contribution
            self.crc_weight = self.crc_weight + confidence
        active = self.crc_weight > 1e-8
        context = torch.where(active, self.crc_sum / self.crc_weight.clamp_min(1e-8),
                              torch.zeros_like(self.crc_sum))
        return context, active.squeeze(-1)


@dataclass
class SharedKVCache:
    key: torch.Tensor | None = None
    value: torch.Tensor | None = None
    gate: torch.Tensor | None = None

    @property
    def length(self) -> int:
        return 0 if self.key is None else int(self.key.size(1))

    def trim_left(self, count: int = 1) -> None:
        if self.key is None:
            return
        count = min(int(count), self.length)
        self.key = self.key[:, count:]
        self.value = self.value[:, count:]
        self.gate = self.gate[:, count:]

    def append(self, key: torch.Tensor, value: torch.Tensor, gate: torch.Tensor) -> None:
        if self.key is None:
            self.key, self.value, self.gate = key, value, gate
        else:
            self.key = torch.cat((self.key, key), dim=1)
            self.value = torch.cat((self.value, value), dim=1)
            self.gate = torch.cat((self.gate, gate), dim=1)


@dataclass
class ARCHKVCache:
    """One shared K/V stream across layers plus one local cache per attention layer."""
    shared: SharedKVCache
    layers: list[AttentionKVCache]
    processed_tokens: int = 0

    @classmethod
    def create(cls, n_layers: int) -> "ARCHKVCache":
        return cls(SharedKVCache(), [AttentionKVCache() for _ in range(n_layers)], 0)

    @property
    def length(self) -> int:
        return self.shared.length

    def trim_left(self, count: int = 1) -> None:
        self.shared.trim_left(count)
        for layer in self.layers:
            layer.trim_left(count)

    def clear(self) -> None:
        self.shared = SharedKVCache()
        self.layers = [AttentionKVCache() for _ in self.layers]
        self.processed_tokens = 0
