from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time


class HLCTC:
    """Deterministic hierarchical controller; thresholds are versioned config."""
    def __init__(self, low: float = 0.35, high: float = 0.70):
        if not (0.0 <= low <= high <= 1.0):
            raise ValueError("seuils HLCTC invalides")
        self.low, self.high = float(low), float(high)

    def route(self, confidence):
        import torch
        return torch.where(confidence >= self.high, 0,
                           torch.where(confidence >= self.low, 1, 2))


class NUCLEUS6:
    """Local allowlist + append-only SHA-256 hash-chain audit.

    This is an integrity/replay-control demonstration, not a signed identity
    system. Production deployments must inject an authenticated principal and
    protect the log and policy file with operating-system controls.
    """
    def __init__(self, log_path: str | Path | None = None, policy: dict[str, bool] | None = None):
        self.log_path = Path(log_path) if log_path else None
        self.policy = dict(policy) if policy is not None else {"local": True}
        self.last_hash = "0" * 64
        self.seen_ids: set[str] = set()
        self.pending_ids: set[str] = set()
        if self.log_path and self.log_path.exists():
            self._verify_existing()

    def _verify_existing(self) -> None:
        prev = "0" * 64
        for line_no, line in enumerate(self.log_path.read_text(encoding="utf-8").splitlines(), 1):
            obj = json.loads(line)
            claimed = obj.pop("record_hash")
            request_id = obj.get("request_id", "")
            if not request_id or request_id in self.seen_ids:
                raise ValueError(f"identifiant NUCLEUS-6 vide/dupliqué ligne {line_no}")
            raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            actual = hashlib.sha256((prev + raw).encode("utf-8")).hexdigest()
            if actual != claimed or obj.get("previous_hash") != prev:
                raise ValueError(f"chaîne NUCLEUS-6 corrompue ligne {line_no}")
            self.seen_ids.add(request_id)
            prev = actual
        self.last_hash = prev

    def authorize(self, request_id: str, principal: str) -> None:
        if not principal or self.policy.get(principal) is not True:
            raise PermissionError(f"principal NUCLEUS-6 non autorisé: {principal!r}")
        if not request_id or request_id in self.seen_ids:
            raise ValueError("identifiant de requête vide ou rejoué")
        self.seen_ids.add(request_id)
        self.pending_ids.add(request_id)

    def record(self, event: str, request_id: str, payload: dict) -> str:
        if request_id not in self.pending_ids:
            raise PermissionError("enregistrement NUCLEUS-6 sans autorisation préalable")
        obj = {"timestamp": time.time(), "event": event, "request_id": request_id,
               "payload": payload, "previous_hash": self.last_hash}
        raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.sha256((self.last_hash + raw).encode("utf-8")).hexdigest()
        obj["record_hash"] = digest
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
        self.last_hash = digest
        self.pending_ids.remove(request_id)
        return digest
