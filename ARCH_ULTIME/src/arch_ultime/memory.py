from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any

import torch


@dataclass
class MPSRecord:
    shape: tuple[int, ...]
    padded_numel: int
    cores: list[torch.Tensor]
    raw_fallback: torch.Tensor | None
    error: float
    checksum: str
    principal: str
    expires_at: float | None
    version: str = "tt-svd-v1"


class MPSADNCodec:
    """Classical tensor-train (MPS) codec with an explicit reconstruction error bound."""
    def __init__(self, max_rank: int = 8, tolerance: float = 1e-3):
        self.max_rank = int(max_rank)
        self.tolerance = float(tolerance)

    @staticmethod
    def _padded_length(n: int) -> int:
        return 1 if n <= 1 else 1 << (n - 1).bit_length()

    @staticmethod
    def _tt_shapes(length: int) -> list[int]:
        return [2] * int(math.log2(length)) if length > 1 else [1]

    def compress(self, tensor: torch.Tensor, principal: str = "local", ttl: float | None = None) -> MPSRecord:
        original = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
        flat = original.flatten()
        padded = self._padded_length(flat.numel())
        x = torch.zeros(padded, dtype=torch.float32)
        x[:flat.numel()] = flat
        checksum = hashlib.sha256(original.numpy().tobytes()).hexdigest()
        if padded == 1:
            cores = [x.reshape(1, 1, 1)]
            recon = x
        else:
            dims = self._tt_shapes(padded)
            work = x.reshape(dims)
            cores: list[torch.Tensor] = []
            r_prev = 1
            for axis, n_axis in enumerate(dims[:-1]):
                matrix = work.reshape(r_prev * n_axis, -1)
                u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
                rank = min(self.max_rank, s.numel())
                # Keep enough singular mass for tolerance where possible.
                tail_energy = torch.cumsum(s.flip(0).square(), dim=0).flip(0)
                total = s.square().sum().clamp_min(1e-12)
                for candidate in range(1, rank + 1):
                    if tail_energy[min(candidate, s.numel() - 1)] / total <= self.tolerance ** 2:
                        rank = candidate
                        break
                u = u[:, :rank]
                s = s[:rank]
                vh = vh[:rank]
                cores.append(u.reshape(r_prev, n_axis, rank))
                work = (s.unsqueeze(1) * vh)
                r_prev = rank
            cores.append(work.reshape(r_prev, dims[-1], 1))
            recon = self._reconstruct_cores(cores).flatten()
        err = float(torch.linalg.vector_norm(recon[:flat.numel()] - flat) / (torch.linalg.vector_norm(flat) + 1e-12))
        raw = None
        if err > self.tolerance:
            # Exact FP32 fallback is preferable to silently violating the bound.
            raw = original.clone()
            cores = []
            err = 0.0
        return MPSRecord(tuple(original.shape), padded, cores, raw, err, checksum,
                         principal, time.time() + ttl if ttl is not None else None)

    @staticmethod
    def _reconstruct_cores(cores: list[torch.Tensor]) -> torch.Tensor:
        value = cores[0]
        for core in cores[1:]:
            value = torch.tensordot(value, core, dims=([-1], [0]))
        return value.reshape(-1)

    def decompress(self, record: MPSRecord, principal: str = "local") -> torch.Tensor:
        if principal != record.principal and record.principal != "*":
            raise PermissionError("ACL mémoire: principal non autorisé")
        if record.expires_at is not None and time.time() > record.expires_at:
            raise KeyError("entrée mémoire expirée")
        if record.raw_fallback is not None:
            out = record.raw_fallback.clone()
        else:
            out = self._reconstruct_cores(record.cores)[:math.prod(record.shape)].reshape(record.shape)
        raw = out.detach().to(dtype=torch.float32, device="cpu").contiguous()
        checksum = hashlib.sha256(raw.numpy().tobytes()).hexdigest()
        if record.error == 0.0 and record.raw_fallback is not None and checksum != record.checksum:
            raise ValueError("checksum MPS-ADN invalide")
        return out


class MPSADNCache:
    def __init__(self, max_entries: int = 128, codec: MPSADNCodec | None = None):
        self.max_entries = int(max_entries)
        self.codec = codec or MPSADNCodec()
        self.records: dict[str, MPSRecord] = {}
        self.order: list[str] = []

    def put(self, key: str, tensor: torch.Tensor, principal: str = "local", ttl: float | None = None) -> float:
        record = self.codec.compress(tensor, principal=principal, ttl=ttl)
        self.records[key] = record
        if key in self.order:
            self.order.remove(key)
        self.order.append(key)
        while len(self.order) > self.max_entries:
            old = self.order.pop(0)
            self.records.pop(old, None)
        return record.error

    def get(self, key: str, principal: str = "local") -> torch.Tensor | None:
        record = self.records.get(key)
        if record is None:
            return None
        try:
            return self.codec.decompress(record, principal=principal)
        except KeyError:
            self.records.pop(key, None)
            if key in self.order:
                self.order.remove(key)
            return None
