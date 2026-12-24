from __future__ import annotations

"""NUCLEUS-6 runtime governance primitives.

This module is intentionally local and bounded.  It implements signed PoO evidence,
anti-replay/hash-chain validation, a local Phase-0 cohort check, COF lifecycle state,
and an HLCTC policy registry.  It does not pretend to provide a distributed quorum or
a hardware-rooted identity service; deployments can supply persistent key/log paths.
"""

from collections import deque
from dataclasses import dataclass
import base64
import hashlib
import json
import os
from pathlib import Path
import secrets
import time
import threading
from datetime import datetime, timezone
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey
)
from cryptography.hazmat.primitives import serialization


def _canonical(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _atomic_json_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.{secrets.token_hex(4)}.tmp")
    data = json.dumps(value, sort_keys=True, ensure_ascii=False,
                      indent=2, allow_nan=False).encode("utf-8")
    fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        if temp.exists():
            temp.unlink()


@dataclass(frozen=True)
class COFState:
    name: str
    use_count: int
    last_seen: float
    archived_at: float | None


class COFLifecycleRegistry:
    """COF lifecycle with signed persistence, leases, CAS transitions and refcounts."""
    ABSENT = "ABSENT"
    EPHEMERAL = "EPHEMERAL"
    SEMI_ACTIVE = "SEMI_ACTIVE"
    ACTIVE = "ACTIVE"
    ARCHIVED = "ARCHIVED"
    COMPONENTS = ("local", "shared", "prefix", "decay")

    def __init__(self, promotion_uses: int = 5,
                 archive_after_seconds: float = 7 * 86400,
                 purge_after_seconds: float = 30 * 86400,
                 state_path: str | Path | None = None, signer=None):
        self.promotion_uses = int(promotion_uses)
        self.archive_after_seconds = float(archive_after_seconds)
        self.purge_after_seconds = float(purge_after_seconds)
        if self.promotion_uses < 1 or self.archive_after_seconds < 0 or self.purge_after_seconds < 0:
            raise ValueError("invalid COF lifecycle thresholds")
        now = time.time()
        self.states = {name: self.EPHEMERAL for name in self.COMPONENTS}
        self.use_counts = {name: 0 for name in self.COMPONENTS}
        self.ref_counts = {name: 0 for name in self.COMPONENTS}
        self.last_seen = {name: now for name in self.COMPONENTS}
        self.archived_at: dict[str, float | None] = {name: None for name in self.COMPONENTS}
        self.transitions: list[dict[str, Any]] = []
        self.state_path = Path(state_path).expanduser() if state_path else None
        self.signer = signer
        self._lock = threading.RLock()
        self._observations = 0
        self._leases: dict[str, tuple[str, str]] = {}
        if self.state_path is not None and self.signer is None:
            raise ValueError("Signed COF persistence requires an Ed25519 signer")
        if self.state_path and self.state_path.exists():
            self._load()

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": "ARCH_COF_STATE_V2",
            "states": dict(self.states),
            "use_counts": dict(self.use_counts),
            "ref_counts": dict(self.ref_counts),
            "last_seen": dict(self.last_seen),
            "archived_at": dict(self.archived_at),
            "transitions": list(self.transitions[-4096:]),
            "observations": self._observations,
        }

    def _persist(self) -> None:
        if self.state_path is None:
            return
        payload = self._payload()
        raw = _canonical(payload)
        wrapper = {
            "payload": payload,
            "signer_key_id": self.signer.key_id,
            "signature": self.signer.sign_payload(raw),
            "payload_sha256": hashlib.sha256(raw).hexdigest(),
        }
        _atomic_json_write(self.state_path, wrapper)

    def _load(self) -> None:
        wrapper = json.loads(self.state_path.read_text(encoding="utf-8"))
        payload = wrapper["payload"]
        raw = _canonical(payload)
        if hashlib.sha256(raw).hexdigest() != wrapper.get("payload_sha256"):
            raise ValueError("COF state digest mismatch")
        if not self.signer.verify_payload(
            raw, wrapper["signature"], wrapper.get("signer_key_id")
        ):
            raise ValueError("COF state signature invalid or signer key changed")
        if payload.get("schema") not in {"ARCH_COF_STATE_V1", "ARCH_COF_STATE_V2"}:
            raise ValueError("unsupported COF state schema")
        states = payload["states"]
        if set(states) != set(self.COMPONENTS) or any(
            state not in {self.ABSENT, self.EPHEMERAL, self.SEMI_ACTIVE, self.ACTIVE, self.ARCHIVED}
            for state in states.values()
        ):
            raise ValueError("invalid COF state manifest")
        self.states = dict(states)
        self.use_counts = {k: int(v) for k, v in payload["use_counts"].items()}
        self.ref_counts = {k: int(v) for k, v in payload.get("ref_counts", {}).items()}
        for component in self.COMPONENTS:
            self.ref_counts.setdefault(component, 0)
        self.last_seen = {k: float(v) for k, v in payload["last_seen"].items()}
        self.archived_at = {k: (None if v is None else float(v))
                            for k, v in payload["archived_at"].items()}
        self.transitions = list(payload.get("transitions", []))[-4096:]
        self._observations = int(payload.get("observations", 0))

    def multipliers(self, device=None, dtype=None):
        import torch
        weights = {
            self.ABSENT: 0.0, self.EPHEMERAL: 1.0,
            self.SEMI_ACTIVE: 0.90, self.ACTIVE: 1.0, self.ARCHIVED: 0.0
        }
        vals = [weights[self.states[name]] for name in self.COMPONENTS]
        return torch.tensor(vals, device=device, dtype=dtype)

    def acquire_lease(self, component: str, owner: str) -> str:
        """Acquire an exclusive transition lease for one component."""
        if component not in self.COMPONENTS or not owner:
            raise ValueError("invalid COF lease request")
        with self._lock:
            if component in self._leases:
                raise RuntimeError(f"COF component {component} already has a lease")
            lease = secrets.token_hex(16)
            self._leases[component] = (lease, str(owner))
            return lease

    def release_lease(self, component: str, lease: str) -> None:
        with self._lock:
            current = self._leases.get(component)
            if current is None or current[0] != lease:
                raise RuntimeError("COF lease token mismatch")
            del self._leases[component]

    def retain_reference(self, component: str) -> int:
        """Pin a COF resource; ARCHIVED -> ABSENT is forbidden while refcount > 0."""
        if component not in self.COMPONENTS:
            raise ValueError("unknown COF component")
        with self._lock:
            self.ref_counts[component] += 1
            try:
                self._persist()
            except Exception:
                self.ref_counts[component] -= 1
                raise
            return self.ref_counts[component]

    def release_reference(self, component: str) -> int:
        if component not in self.COMPONENTS:
            raise ValueError("unknown COF component")
        with self._lock:
            if self.ref_counts[component] <= 0:
                raise RuntimeError("COF reference count underflow")
            self.ref_counts[component] -= 1
            try:
                self._persist()
            except Exception:
                self.ref_counts[component] += 1
                raise
            return self.ref_counts[component]

    def _transition(self, component: str, expected: str, target: str,
                    now: float, **details) -> None:
        """Lease-protected compare-and-swap; roll back on persistence failure."""
        lease = self.acquire_lease(component, f"cof-transition:{threading.get_ident()}")
        old_state = self.states[component]
        old_archived = self.archived_at[component]
        old_count = self.use_counts[component]
        old_len = len(self.transitions)
        try:
            if old_state != expected:
                raise RuntimeError(
                    f"COF compare-and-swap failed for {component}: expected {expected}, got {old_state}")
            if target == self.ABSENT and self.ref_counts[component] != 0:
                raise RuntimeError("COF garbage collection blocked by active references")
            self.states[component] = target
            if target == self.ARCHIVED:
                self.archived_at[component] = now
                self.use_counts[component] = 0
            if target == self.ABSENT:
                self.archived_at[component] = None
            self.transitions.append({
                "component": component, "from": expected, "to": target, "at": now,
                **details,
            })
            self._persist()
        except Exception:
            self.states[component] = old_state
            self.archived_at[component] = old_archived
            self.use_counts[component] = old_count
            del self.transitions[old_len:]
            raise
        finally:
            self.release_lease(component, lease)

    def observe(self, cof_gates, risk, path_outputs, hidden, now: float | None = None):
        """Apply usage decay, Lrec checks and CAS transitions across the four COF paths."""
        with self._lock:
            old_states = dict(self.states)
            old_counts = dict(self.use_counts)
            old_refs = dict(self.ref_counts)
            old_last_seen = dict(self.last_seen)
            old_archived = dict(self.archived_at)
            old_transitions_len = len(self.transitions)
            old_observations = self._observations
            now = time.time() if now is None else float(now)
            detached_gates = cof_gates.detach()
            detached_risk = risk.detach()
            try:
                for index, name in enumerate(self.COMPONENTS):
                    used = detached_gates[..., index] > 0.5
                    count = int(used.sum().item())
                    if count:
                        self.use_counts[name] += count
                        self.last_seen[name] = now
                        if self.states[name] == self.ABSENT:
                            self._transition(name, self.ABSENT, self.EPHEMERAL, now)
                        if self.states[name] == self.EPHEMERAL and self.use_counts[name] >= self.promotion_uses:
                            self._transition(name, self.EPHEMERAL, self.SEMI_ACTIVE, now,
                                             use_count=self.use_counts[name])
                        if self.states[name] == self.SEMI_ACTIVE:
                            pred = path_outputs[index].detach()
                            target = hidden.detach()
                            lrec = float((pred - target).square().mean().item())
                            active_risk = float(detached_risk[used].mean().item()) if used.any() else 1.0
                            if lrec < 0.12 and active_risk < 0.50:
                                self._transition(name, self.SEMI_ACTIVE, self.ACTIVE, now,
                                                 lrec=lrec, risk=active_risk)
                    elif self.states[name] in {self.EPHEMERAL, self.SEMI_ACTIVE, self.ACTIVE}:
                        if now - self.last_seen[name] >= self.archive_after_seconds:
                            self._transition(name, self.states[name], self.ARCHIVED, now)
                    elif self.states[name] == self.ARCHIVED and self.archived_at[name] is not None:
                        if (self.use_counts[name] == 0 and self.ref_counts[name] == 0 and
                                now - self.archived_at[name] >= self.purge_after_seconds):
                            self._transition(name, self.ARCHIVED, self.ABSENT, now)
                self._observations += 1
                if self._observations % 32 == 0:
                    self._persist()
            except Exception:
                self.states = old_states
                self.use_counts = old_counts
                self.ref_counts = old_refs
                self.last_seen = old_last_seen
                self.archived_at = old_archived
                del self.transitions[old_transitions_len:]
                self._observations = old_observations
                raise
            return {name: self.states[name] for name in self.COMPONENTS}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                name: {
                    "state": self.states[name],
                    "use_count": self.use_counts[name],
                    "ref_count": self.ref_counts[name],
                    "last_seen": self.last_seen[name],
                    "archived_at": self.archived_at[name],
                    "lease_active": name in self._leases,
                }
                for name in self.COMPONENTS
            }

class Ed25519ProofOfObservationLedger:
    """Ed25519-signed PoO journal with nonce anti-replay and SHA-256 chaining.

    When ARCH_NUCLEUS_PRIVATE_KEY and ARCH_NUCLEUS_LOG are set, the key and
    append-only JSONL journal persist across process restarts. Without these
    settings, a fresh ephemeral signing key and in-memory journal are used.
    """
    def __init__(self, private_key_path: str | Path | None = None,
                 log_path: str | Path | None = None, max_memory_records: int = 100000):
        private_key_path = private_key_path or os.getenv("ARCH_NUCLEUS_PRIVATE_KEY")
        log_path = log_path or os.getenv("ARCH_NUCLEUS_LOG")
        self.private_key_path = Path(private_key_path).expanduser() if private_key_path else None
        self.log_path = Path(log_path).expanduser() if log_path else None
        if self.log_path is not None and self.private_key_path is None:
            raise ValueError("Persistent PoO journal requires ARCH_NUCLEUS_PRIVATE_KEY")
        self.records = deque(maxlen=int(max_memory_records))
        self.used_nonces: set[str] = set()
        self.used_ids: set[str] = set()
        self.last_sequence_by_source: dict[str, int] = {}
        self.source_epochs: dict[str, str] = {}
        self.previous_hash = "0" * 64
        self._private_key = self._load_or_create_key()
        self._public_key = self._private_key.public_key()
        if self.private_key_path is not None:
            key_time = self.private_key_path.stat().st_mtime
        else:
            key_time = time.time()
        self.key_source_epoch = datetime.fromtimestamp(
            key_time, tz=timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        if self.log_path and self.log_path.exists():
            if self.private_key_path is None:
                raise ValueError("Persistent PoO journal requires ARCH_NUCLEUS_PRIVATE_KEY")
            self._load_existing()

    def _load_or_create_key(self):
        if self.private_key_path is None:
            return Ed25519PrivateKey.generate()
        self.private_key_path.parent.mkdir(parents=True, exist_ok=True)
        if self.private_key_path.exists():
            raw = self.private_key_path.read_bytes()
            if len(raw) != 32:
                raise ValueError("Ed25519 private key file must contain exactly 32 raw bytes")
            return Ed25519PrivateKey.from_private_bytes(raw)
        key = Ed25519PrivateKey.generate()
        raw = key.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption())
        fd = os.open(self.private_key_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        return key

    @property
    def public_key_b64(self) -> str:
        raw = self._public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw)
        return base64.b64encode(raw).decode("ascii")

    @property
    def key_id(self) -> str:
        raw = self._public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw)
        return hashlib.sha256(raw).hexdigest()

    def sign_payload(self, payload: bytes) -> str:
        return base64.b64encode(self._private_key.sign(payload)).decode("ascii")

    def verify_payload(self, payload: bytes, signature: str, key_id: str | None = None) -> bool:
        try:
            if key_id is not None and key_id != self.key_id:
                return False
            self._public_key.verify(base64.b64decode(signature, validate=True), payload)
            return True
        except Exception:
            return False

    @staticmethod
    def _unsigned_record(record: dict[str, Any]) -> dict[str, Any]:
        unsigned = {k: v for k, v in record.items()
                    if k not in {"signature", "record_hash"}}
        sig_info = unsigned.get("sig_info")
        if isinstance(sig_info, dict):
            unsigned["sig_info"] = {k: v for k, v in sig_info.items() if k != "signature"}
        return unsigned

    def _verify_record(self, record: dict[str, Any], expected_previous: str) -> None:
        signature = base64.b64decode(record["signature"], validate=True)
        unsigned = self._unsigned_record(record)
        if unsigned.get("previous_hash") != expected_previous:
            raise ValueError("PoO hash-chain predecessor mismatch")
        actual_hash = hashlib.sha256(
            (expected_previous + _canonical(unsigned).decode("utf-8")).encode("utf-8")
        ).hexdigest()
        if actual_hash != record.get("record_hash"):
            raise ValueError("PoO record hash mismatch")
        self._public_key.verify(signature, _canonical(unsigned))
        nonce, request_id = unsigned.get("nonce"), unsigned.get("request_id")
        if not nonce or not request_id or nonce in self.used_nonces or request_id in self.used_ids:
            raise ValueError("PoO nonce/request replay detected")
        source_id = str(unsigned.get("src_id", unsigned.get("module", "unknown")))
        sequence_id = int(unsigned.get("sequence_id", 0))
        epoch = str(unsigned.get("source_epoch", ""))
        last_sequence = self.last_sequence_by_source.get(source_id, 0)
        prior_epoch = self.source_epochs.get(source_id)
        if sequence_id <= last_sequence:
            raise ValueError("PoO sequence_id is not strictly increasing")
        if prior_epoch is not None and epoch < prior_epoch:
            raise ValueError("PoO source_epoch moved backwards")
        self.last_sequence_by_source[source_id] = sequence_id
        self.source_epochs[source_id] = epoch
        self.used_nonces.add(nonce)
        self.used_ids.add(request_id)
        self.previous_hash = actual_hash
        self.records.append(record)

    def _load_existing(self) -> None:
        previous = "0" * 64
        for line_no, line in enumerate(self.log_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            try:
                self._verify_record(record, previous)
            except Exception as exc:
                raise ValueError(f"PoO journal invalid at line {line_no}: {exc}") from exc
            previous = record["record_hash"]
        self.previous_hash = previous

    def issue(self, *, module: str, layer: int, score: float,
              local_score: float, context_score: float, history_score: float,
              severity: str, action: str, flags: dict[str, Any],
              ttl_seconds: int = 600, subject: str | None = None,
              manifest_ref: dict[str, Any] | None = None,
              window_hash: str | None = None,
              key_certificate: dict[str, Any] | None = None) -> dict[str, Any]:
        values = [score, local_score, context_score, history_score]
        if not all(float("-inf") < float(v) < float("inf") for v in values):
            raise ValueError("PoO scores must be finite")
        if not 1 <= int(ttl_seconds) <= 86400:
            raise ValueError("PoO ttl_seconds must be between 1 and 86400")
        request_id = secrets.token_hex(16)
        nonce = secrets.token_hex(24)
        payload_hash = hashlib.sha256(_canonical(flags)).hexdigest()
        source_id = f"{module}:{int(layer)}"
        sequence_id = self.last_sequence_by_source.get(source_id, 0) + 1
        now = datetime.now(timezone.utc)
        timestamp = now.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        suggested_actions = {
            "ALLOW": "noop",
            "FAILSOFT_FALLBACK": "escalate_phase0",
            "ISOLATE_AND_FALLBACK": "isolate_namespace",
        }
        local_key_certificate = {
            "pubkey_id": self.key_id,
            "role": str(module),
            "pubkey_base64": self.public_key_b64,
            "source_epoch": self.key_source_epoch,
            "certificate_type": "self-signed-local-key-record",
        }
        key_certificate = key_certificate or local_key_certificate
        unsigned = {
            "schema": "ARCH_NUCLEUS_POO_V1",
            "msg_id": request_id,
            "src_id": source_id,
            "dst_id": "NUCLEUS-6",
            "ts": timestamp,
            "nonce": nonce,
            "sequence_id": sequence_id,
            "source_epoch": self.key_source_epoch,
            "ttl_seconds": int(ttl_seconds),
            "subject": str(subject or f"{module}/layer/{int(layer)}"),
            "manifest_ref": manifest_ref or {
                "manifest_id": f"local-key-{self.key_id[:16]}",
                "manifest_sha256": hashlib.sha256(_canonical(key_certificate)).hexdigest(),
                "manifest_path": str(self.private_key_path or "ephemeral"),
            },
            "window_hash": str(window_hash or payload_hash),
            "anomaly_score": float(score),
            "suggested_action": suggested_actions.get(str(action), "monitor"),
            "sig_info": {
                "scheme": "Ed25519",
                "sig_format_version": "1.0",
                "pubkey_id": self.key_id,
                "pubkey_cert": base64.b64encode(_canonical(key_certificate)).decode("ascii"),
            },
            "request_id": request_id,
            "timestamp_ns": time.time_ns(),
            "module": str(module),
            "layer": int(layer),
            "score": float(score),
            "components": {
                "local": float(local_score),
                "context": float(context_score),
                "history": float(history_score),
                "formula": "0.60*local + 0.25*context + 0.15*history",
            },
            "severity": str(severity),
            "action": str(action),
            "payload_sha256": payload_hash,
            "flags": dict(flags),
            "previous_hash": self.previous_hash,
            "public_key": self.public_key_b64,
        }
        record_hash = hashlib.sha256(
            (self.previous_hash + _canonical(unsigned).decode("utf-8")).encode("utf-8")
        ).hexdigest()
        signature = base64.b64encode(self._private_key.sign(_canonical(unsigned))).decode("ascii")
        record = {**unsigned, "record_hash": record_hash, "signature": signature,
                  "sig_info": {**unsigned["sig_info"], "signature": signature}}
        self._public_key.verify(base64.b64decode(signature), _canonical(unsigned))
        if nonce in self.used_nonces or request_id in self.used_ids:
            raise RuntimeError("PoO nonce collision / replay")
        self.used_nonces.add(nonce)
        self.used_ids.add(request_id)
        self.last_sequence_by_source[source_id] = sequence_id
        self.source_epochs[source_id] = self.key_source_epoch
        self.previous_hash = record_hash
        self.records.append(record)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        return record

    def verify_live_packet(self, record: dict[str, Any], now: datetime | None = None) -> bool:
        """Verify signature, TTL, source epoch, monotonic sequence and replay tuple."""
        if not self.verify(record):
            return False
        now = now or datetime.now(timezone.utc)
        try:
            stamp = datetime.fromisoformat(str(record["ts"]).replace("Z", "+00:00"))
            ttl = int(record["ttl_seconds"])
            if not 1 <= ttl <= 86400:
                return False
            age = (now - stamp).total_seconds()
            if age < -1.0 or age > ttl:
                return False
            source_id = str(record["src_id"])
            sequence_id = int(record["sequence_id"])
            if sequence_id <= self.last_sequence_by_source.get(source_id, 0):
                return False
            epoch = str(record["source_epoch"])
            if epoch < self.source_epochs.get(source_id, epoch):
                return False
            nonce = str(record["nonce"])
            if nonce in self.used_nonces:
                return False
            return True
        except Exception:
            return False

    def verify(self, record: dict[str, Any]) -> bool:
        try:
            unsigned = self._unsigned_record(record)
            signature = base64.b64decode(record["signature"], validate=True)
            self._public_key.verify(signature, _canonical(unsigned))
            expected_hash = hashlib.sha256(
                (unsigned["previous_hash"] + _canonical(unsigned).decode("utf-8")).encode("utf-8")
            ).hexdigest()
            return expected_hash == record["record_hash"]
        except Exception:
            return False

    def verify_chain(self) -> bool:
        previous = "0" * 64
        for record in self.records:
            unsigned = self._unsigned_record(record)
            if not self.verify(record) or unsigned["previous_hash"] != previous:
                return False
            previous = record["record_hash"]
        return previous == self.previous_hash


class ARCHInternalPKI:
    """Offline four-tier Ed25519 PKI: root, domain, TSN and temporary attestations.

    Root and domain keys are local-only private files with restrictive permissions.
    Each TSN public key is certified by its domain key; the domain certificate and
    key manifest are signed by the root-HLCTC key. Temporary attestation keys are
    short-lived and signed by the TSN key.
    """
    MAX_TSN_AGE_SECONDS = 90 * 86400
    OLD_MANIFEST_GRACE_SECONDS = 72 * 3600

    def __init__(self, state_dir: str | Path, layer_id: int, tsn_ledger):
        self.state_dir = Path(state_dir).expanduser()
        self.layer_id = int(layer_id)
        self.domain_id = f"attention-domain-{self.layer_id}"
        self.root_key_path = self.state_dir / "root_hlctc.ed25519"
        self.domain_key_path = self.state_dir / f"domain_{self.layer_id}.ed25519"
        self.manifest_path = self.state_dir / f"key_manifest_layer_{self.layer_id}.signed.json"
        self.tsn_ledger = tsn_ledger
        self.root_key = self._load_or_create_key(self.root_key_path)
        self.domain_key = self._load_or_create_key(self.domain_key_path)
        self.revoked_keys: set[str] = set()
        self.previous_manifest: dict[str, Any] | None = None
        self.previous_manifest_expires_at: float | None = None
        self.domain_certificate = self._make_domain_certificate()
        self.tsn_certificate = self._make_tsn_certificate()
        self.manifest = self._make_manifest()
        if self.manifest_path.exists():
            self._load_and_verify_manifest()
        else:
            self._persist_manifest()

    @staticmethod
    def _load_or_create_key(path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raw = path.read_bytes()
            if len(raw) != 32:
                raise ValueError(f"Ed25519 key file must contain exactly 32 bytes: {path}")
            return Ed25519PrivateKey.from_private_bytes(raw)
        key = Ed25519PrivateKey.generate()
        raw = key.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption())
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        return key

    @staticmethod
    def _pub_raw(key) -> bytes:
        return key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw)

    @classmethod
    def _pub_b64(cls, key) -> str:
        return base64.b64encode(cls._pub_raw(key)).decode("ascii")

    @classmethod
    def _key_id(cls, key) -> str:
        return hashlib.sha256(cls._pub_raw(key)).hexdigest()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

    def _make_domain_certificate(self) -> dict[str, Any]:
        issued = self._now()
        payload = {
            "schema": "ARCH_DOMAIN_KEY_CERT_V1",
            "domain_id": self.domain_id,
            "pubkey_id": self._key_id(self.domain_key.public_key()),
            "pubkey_base64": self._pub_b64(self.domain_key.public_key()),
            "role": "ARCH-DOMAIN",
            "issued_at": issued,
            "valid_to": datetime.fromtimestamp(
                time.time() + self.MAX_TSN_AGE_SECONDS * 4, timezone.utc
            ).isoformat(timespec="seconds").replace("+00:00", "Z"),
        }
        raw = _canonical(payload)
        return {
            "payload": payload,
            "issuer_key_id": self._key_id(self.root_key.public_key()),
            "signature": base64.b64encode(self.root_key.sign(raw)).decode("ascii"),
        }

    def _make_tsn_certificate(self) -> dict[str, Any]:
        issued = self._now()
        payload = {
            "schema": "ARCH_TSN_KEY_CERT_V1",
            "pubkey_id": self.tsn_ledger.key_id,
            "pubkey_base64": self.tsn_ledger.public_key_b64,
            "role": "TSN-Core",
            "domain_id": self.domain_id,
            "issued_at": issued,
            "valid_to": datetime.fromtimestamp(
                time.time() + self.MAX_TSN_AGE_SECONDS, timezone.utc
            ).isoformat(timespec="seconds").replace("+00:00", "Z"),
        }
        raw = _canonical(payload)
        return {
            "payload": payload,
            "domain_certificate": self.domain_certificate,
            "issuer_key_id": self._key_id(self.domain_key.public_key()),
            "signature": base64.b64encode(self.domain_key.sign(raw)).decode("ascii"),
        }

    def _make_manifest(self) -> dict[str, Any]:
        now = self._now()
        payload = {
            "schema": "ARCH_KEY_MANIFEST_V1",
            "key_manifest_version": "1.1",
            "root_pubkey_id": self._key_id(self.root_key.public_key()),
            "valid_from": now,
            "valid_to": datetime.fromtimestamp(
                time.time() + self.MAX_TSN_AGE_SECONDS, timezone.utc
            ).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "trusted_keys": [self.tsn_certificate],
            "revoked_keys": sorted(self.revoked_keys),
            # The previous-manifest expiry is part of the root-signed payload;
            # process restarts therefore cannot silently extend the grace period.
            "previous_manifest_sha256": (
                hashlib.sha256(_canonical(self.previous_manifest)).hexdigest()
                if self.previous_manifest is not None else None
            ),
            "previous_manifest_expires_at": (
                datetime.fromtimestamp(
                    self.previous_manifest_expires_at, timezone.utc
                ).isoformat(timespec="seconds").replace("+00:00", "Z")
                if self.previous_manifest_expires_at is not None else None
            ),
        }
        raw = _canonical(payload)
        return {
            "payload": payload,
            "signature_root": base64.b64encode(self.root_key.sign(raw)).decode("ascii"),
            "payload_sha256": hashlib.sha256(raw).hexdigest(),
        }

    def _persist_manifest(self) -> None:
        wrapper = dict(self.manifest)
        wrapper["previous_manifest"] = self.previous_manifest
        _atomic_json_write(self.manifest_path, wrapper)

    def _verify_manifest_wrapper(self, wrapper: dict[str, Any]) -> None:
        payload = wrapper["payload"]
        raw = _canonical(payload)
        if hashlib.sha256(raw).hexdigest() != wrapper.get("payload_sha256"):
            raise ValueError("ARCH key manifest digest mismatch")
        if payload.get("root_pubkey_id") != self._key_id(self.root_key.public_key()):
            raise ValueError("ARCH key manifest root key mismatch")
        self.root_key.public_key().verify(
            base64.b64decode(wrapper["signature_root"], validate=True), raw)

    def _load_and_verify_manifest(self) -> None:
        old = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._verify_manifest_wrapper(old)
        payload = old["payload"]
        self.revoked_keys = set(map(str, payload.get("revoked_keys", [])))
        current_ids = {
            str(item.get("payload", {}).get("pubkey_id"))
            for item in payload.get("trusted_keys", [])
        }
        active_id = self.tsn_ledger.key_id
        now = time.time()

        # Restore the previous trust bucket only for the absolute, signed expiry
        # persisted by the last rotation. Restarting does not reset its TTL.
        previous = old.get("previous_manifest")
        previous_expiry_raw = payload.get("previous_manifest_expires_at")
        previous_expiry = None
        if previous is not None and previous_expiry_raw:
            previous_expiry = datetime.fromisoformat(
                previous_expiry_raw.replace("Z", "+00:00")).timestamp()
            expected_digest = payload.get("previous_manifest_sha256")
            actual_digest = hashlib.sha256(_canonical(previous)).hexdigest()
            if expected_digest != actual_digest:
                raise ValueError("previous ARCH key manifest digest mismatch")
            self._verify_manifest_wrapper(previous)
            if now > previous_expiry:
                previous = None
                previous_expiry = None

        if active_id in current_ids:
            # Same TSN key: preserve its already-issued certificate and manifest.
            self.manifest = old
            self.tsn_certificate = next(
                item for item in payload["trusted_keys"]
                if item.get("payload", {}).get("pubkey_id") == active_id
            )
            self.previous_manifest = previous
            self.previous_manifest_expires_at = previous_expiry
            return

        # A genuinely new TSN key is being activated. Keep the previous signed
        # trust bucket for exactly 72 hours, then accept only the new manifest.
        self.previous_manifest = old
        self.previous_manifest_expires_at = now + self.OLD_MANIFEST_GRACE_SECONDS
        self.manifest = self._make_manifest()
        self._persist_manifest()

    def verify_tsn_certificate(self, certificate: dict[str, Any]) -> bool:
        try:
            payload = certificate["payload"]
            domain_cert = certificate["domain_certificate"]
            domain_payload = domain_cert["payload"]
            root_pub = Ed25519PublicKey.from_public_bytes(
                base64.b64decode(domain_payload["pubkey_base64"], validate=True))
            self.root_key.public_key().verify(
                base64.b64decode(domain_cert["signature"], validate=True),
                _canonical(domain_payload))
            if domain_payload["pubkey_id"] != self._key_id(root_pub):
                return False
            domain_pub = root_pub
            domain_pub.verify(
                base64.b64decode(certificate["signature"], validate=True),
                _canonical(payload))
            if payload["domain_id"] != self.domain_id:
                return False
            if payload["pubkey_id"] in self.revoked_keys:
                return False
            trusted_current = {
                item.get("payload", {}).get("pubkey_id")
                for item in self.manifest.get("payload", {}).get("trusted_keys", [])
            }
            trusted_previous = set()
            if (self.previous_manifest is not None and
                    self.previous_manifest_expires_at is not None and
                    time.time() <= self.previous_manifest_expires_at):
                trusted_previous = {
                    item.get("payload", {}).get("pubkey_id")
                    for item in self.previous_manifest.get("payload", {}).get("trusted_keys", [])
                }
            if payload["pubkey_id"] not in trusted_current | trusted_previous:
                return False
            now = datetime.now(timezone.utc)
            issued = datetime.fromisoformat(payload["issued_at"].replace("Z", "+00:00"))
            expires = datetime.fromisoformat(payload["valid_to"].replace("Z", "+00:00"))
            return issued <= now <= expires
        except Exception:
            return False

    def verify_poo_record(self, record: dict[str, Any]) -> bool:
        try:
            encoded = record["sig_info"]["pubkey_cert"]
            certificate = json.loads(base64.b64decode(encoded, validate=True))
            if not self.verify_tsn_certificate(certificate):
                return False
            payload = certificate["payload"]
            if payload["pubkey_id"] != record["sig_info"]["pubkey_id"]:
                return False
            if payload["pubkey_base64"] != record["public_key"]:
                return False
            public_key = Ed25519PublicKey.from_public_bytes(
                base64.b64decode(payload["pubkey_base64"], validate=True))
            unsigned = Ed25519ProofOfObservationLedger._unsigned_record(record)
            public_key.verify(
                base64.b64decode(record["signature"], validate=True),
                _canonical(unsigned))
            expected_hash = hashlib.sha256(
                (unsigned["previous_hash"] + _canonical(unsigned).decode("utf-8")).encode("utf-8")
            ).hexdigest()
            if expected_hash != record.get("record_hash"):
                return False
            stamp = datetime.fromisoformat(record["ts"].replace("Z", "+00:00"))
            age = (datetime.now(timezone.utc) - stamp).total_seconds()
            return -1.0 <= age <= int(record["ttl_seconds"])
        except Exception:
            return False

    def rotate_manifest(self, new_certificate: dict[str, Any]) -> None:
        if not self.verify_tsn_certificate(new_certificate):
            raise ValueError("new TSN certificate is invalid")
        self.previous_manifest = self.manifest
        self.previous_manifest_expires_at = time.time() + self.OLD_MANIFEST_GRACE_SECONDS
        payload = dict(self.manifest["payload"])
        payload["trusted_keys"] = [new_certificate]
        payload["valid_from"] = self._now()
        payload["valid_to"] = new_certificate["payload"]["valid_to"]
        raw = _canonical(payload)
        self.manifest = {
            "payload": payload,
            "signature_root": base64.b64encode(self.root_key.sign(raw)).decode("ascii"),
            "payload_sha256": hashlib.sha256(raw).hexdigest(),
        }
        self._persist_manifest()

    def revoke_key(self, key_id: str) -> None:
        self.revoked_keys.add(str(key_id))
        payload = dict(self.manifest["payload"])
        payload["revoked_keys"] = sorted(self.revoked_keys)
        raw = _canonical(payload)
        self.manifest = {
            "payload": payload,
            "signature_root": base64.b64encode(self.root_key.sign(raw)).decode("ascii"),
            "payload_sha256": hashlib.sha256(raw).hexdigest(),
        }
        self._persist_manifest()

    def rotation_due(self) -> bool:
        issued = datetime.fromisoformat(
            self.tsn_certificate["payload"]["issued_at"].replace("Z", "+00:00"))
        return (datetime.now(timezone.utc) - issued).total_seconds() >= self.MAX_TSN_AGE_SECONDS

    def issue_temporary_attestation_key(self, principal: str, ttl_hours: int = 24) -> dict[str, Any]:
        if not 1 <= int(ttl_hours) <= 24:
            raise ValueError("temporary attestation TTL must be between 1 and 24 hours")
        key = Ed25519PrivateKey.generate()
        issued = self._now()
        payload = {
            "schema": "ARCH_TEMP_ATTESTATION_CERT_V1",
            "pubkey_id": self._key_id(key.public_key()),
            "pubkey_base64": self._pub_b64(key.public_key()),
            "principal": str(principal),
            "role": "TEMPORARY-ATTESTATION",
            "issued_at": issued,
            "valid_to": datetime.fromtimestamp(
                time.time() + int(ttl_hours) * 3600, timezone.utc
            ).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "issuer_tsn_key_id": self.tsn_ledger.key_id,
        }
        cert = {
            "payload": payload,
            "signature_tsn": base64.b64encode(
                self.tsn_ledger._private_key.sign(_canonical(payload))
            ).decode("ascii"),
        }
        private_raw = key.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption())
        return {
            "private_key_base64": base64.b64encode(private_raw).decode("ascii"),
            "certificate": cert,
        }


class HLCTCPolicyRegistry:
    """Versioned HLCTC policy manifest with optional Ed25519-signed persistence."""
    def __init__(self, manifest_path: str | Path | None = None, signer=None,
                 on_revoke=None):
        self.version = 1
        self.banned_blocks: set[str] = set()
        self.purged_subspaces: set[int] = set()
        self.revoked_keys: set[str] = set()
        self.promoted_cof: set[str] = set()
        self.history: list[dict[str, Any]] = []
        self.manifest_path = Path(manifest_path).expanduser() if manifest_path else None
        self.signer = signer
        self.on_revoke = on_revoke
        self.persistence_error = False
        self._lock = threading.RLock()
        if self.manifest_path is not None and self.signer is None:
            raise ValueError("Signed HLCTC policy persistence requires an Ed25519 signer")
        if self.manifest_path and self.manifest_path.exists():
            self._load()

    def _restore(self, payload: dict[str, Any]) -> None:
        if payload.get("schema") != "ARCH_HLCTC_POLICY_V1":
            raise ValueError("unsupported HLCTC policy schema")
        self.version = int(payload["version"])
        self.banned_blocks = set(map(str, payload["banned_blocks"]))
        self.purged_subspaces = set(map(int, payload["purged_subspaces"]))
        self.revoked_keys = set(map(str, payload["revoked_keys"]))
        self.promoted_cof = set(map(str, payload["promoted_cof"]))
        self.history = list(payload.get("history", []))[-4096:]

    def _load(self) -> None:
        wrapper = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        payload = wrapper["payload"]
        raw = _canonical(payload)
        if hashlib.sha256(raw).hexdigest() != wrapper.get("payload_sha256"):
            raise ValueError("HLCTC policy manifest digest mismatch")
        if not self.signer.verify_payload(
            raw, wrapper["signature"], wrapper.get("signer_key_id")
        ):
            raise ValueError("HLCTC policy manifest signature invalid or signer key changed")
        self._restore(payload)

    def _persist(self) -> None:
        if self.manifest_path is None:
            return
        payload = self.manifest()
        raw = _canonical(payload)
        wrapper = {
            "payload": payload,
            "signer_key_id": self.signer.key_id,
            "signature": self.signer.sign_payload(raw),
            "payload_sha256": hashlib.sha256(raw).hexdigest(),
        }
        _atomic_json_write(self.manifest_path, wrapper)
        self.persistence_error = False

    def _commit(self, operation: str, subject: str) -> None:
        self.version += 1
        self.history.append({
            "version": self.version, "operation": operation,
            "subject": subject, "timestamp_ns": time.time_ns()
        })
        self.history = self.history[-4096:]
        try:
            self._persist()
        except Exception:
            self.persistence_error = True
            raise

    def ban_block(self, block_id: str) -> None:
        with self._lock:
            self.banned_blocks.add(str(block_id))
            self._commit("BAN_BLOCK", str(block_id))

    def purge_subspace(self, subspace_id: int) -> None:
        with self._lock:
            self.purged_subspaces.add(int(subspace_id))
            self._commit("PURGE_SUBSPACE", str(int(subspace_id)))

    def revoke_key(self, key_id: str) -> None:
        with self._lock:
            if self.on_revoke is not None:
                self.on_revoke(str(key_id))
            self.revoked_keys.add(str(key_id))
            self._commit("REVOKE_KEY", str(key_id))

    def promote_cof(self, component: str) -> None:
        if component not in COFLifecycleRegistry.COMPONENTS:
            raise ValueError(f"Unknown COF component: {component}")
        with self._lock:
            self.promoted_cof.add(component)
            self._commit("PROMOTE_COF", component)

    def authorize(self, *, block_id: str | None = None,
                  subspace_ids: list[int] | None = None,
                  key_id: str | None = None) -> bool:
        if self.persistence_error:
            return False
        if block_id is not None and str(block_id) in self.banned_blocks:
            return False
        if key_id is not None and str(key_id) in self.revoked_keys:
            return False
        if subspace_ids and self.purged_subspaces.intersection(map(int, subspace_ids)):
            return False
        return True

    def manifest(self) -> dict[str, Any]:
        return {
            "schema": "ARCH_HLCTC_POLICY_V1",
            "version": self.version,
            "banned_blocks": sorted(self.banned_blocks),
            "purged_subspaces": sorted(self.purged_subspaces),
            "revoked_keys": sorted(self.revoked_keys),
            "promoted_cof": sorted(self.promoted_cof),
            "history": list(self.history),
        }


class Phase0CohortVerifier:
    """Bounded, non-blocking cohort verifier for signed PoO packets.

    It groups similar signed observations from distinct sources inside a 0.5–5 s
    window. Network transport is deliberately injected by the caller: this class
    verifies and aggregates received records but does not silently open ports.
    """
    def __init__(self, window_seconds: float = 5.0, min_sources: int = 3,
                 state_path: str | Path | None = None, signer=None,
                 max_records: int = 2048):
        if not 0.5 <= float(window_seconds) <= 5.0:
            raise ValueError("Phase-0 window must be between 0.5 and 5 seconds")
        if int(min_sources) < 2:
            raise ValueError("Phase-0 quorum requires at least two distinct sources")
        self.window_seconds = float(window_seconds)
        self.min_sources = int(min_sources)
        self.state_path = Path(state_path).expanduser() if state_path else None
        self.signer = signer
        self.max_records = int(max_records)
        self.events = deque(maxlen=self.max_records)
        self.seen_ids: set[str] = set()
        # Durable source-level replay protection. Sequence monotonicity survives
        # the event-window prune; nonce cache is bounded by max_records.
        self.used_nonces: set[str] = set()
        self.last_sequence_by_source: dict[str, int] = {}
        self.source_epochs: dict[str, str] = {}
        self._lock = threading.RLock()
        self.persistence_error = False
        if self.state_path is not None and self.signer is None:
            raise ValueError("Persistent Phase-0 cohort requires an Ed25519 signer")
        if self.state_path and self.state_path.exists():
            self._load()

    @staticmethod
    def fingerprint(record: dict[str, Any]) -> str:
        flags = record.get("flags", {})
        def is_active(value):
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)):
                return value != 0 and (not isinstance(value, float) or value == value)
            return bool(value)
        active = sorted(str(key) for key, value in flags.items() if is_active(value))
        normalized = {
            "active_flags": active,
            "suggested_action": str(record.get("suggested_action", "")),
            "severity_band": str(record.get("severity", "")),
        }
        return hashlib.sha256(_canonical(normalized)).hexdigest()

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": "ARCH_PHASE0_COHORT_V2",
            "window_seconds": self.window_seconds,
            "min_sources": self.min_sources,
            "events": list(self.events),
            "seen_ids": sorted(self.seen_ids),
            "used_nonces": sorted(self.used_nonces),
            "last_sequence_by_source": dict(self.last_sequence_by_source),
            "source_epochs": dict(self.source_epochs),
        }

    def _persist(self) -> None:
        if self.state_path is None:
            return
        raw = _canonical(self._payload())
        wrapper = {
            "payload": self._payload(),
            "signer_key_id": self.signer.key_id,
            "signature": self.signer.sign_payload(raw),
            "payload_sha256": hashlib.sha256(raw).hexdigest(),
        }
        _atomic_json_write(self.state_path, wrapper)

    def _load(self) -> None:
        wrapper = json.loads(self.state_path.read_text(encoding="utf-8"))
        payload = wrapper["payload"]
        raw = _canonical(payload)
        if hashlib.sha256(raw).hexdigest() != wrapper.get("payload_sha256"):
            raise ValueError("Phase-0 cohort state digest mismatch")
        if not self.signer.verify_payload(raw, wrapper["signature"],
                                          wrapper.get("signer_key_id")):
            raise ValueError("Phase-0 cohort state signature invalid")
        if payload.get("schema") != "ARCH_PHASE0_COHORT_V2":
            raise ValueError("unsupported Phase-0 cohort state; V2 anti-replay state is required")
        self.events = deque(payload.get("events", []), maxlen=self.max_records)
        self.seen_ids = set(map(str, payload.get("seen_ids", [])))
        self.used_nonces = set(map(str, payload.get("used_nonces", [])))
        self.last_sequence_by_source = {
            str(k): int(v) for k, v in payload.get("last_sequence_by_source", {}).items()
        }
        self.source_epochs = {str(k): str(v) for k, v in payload.get("source_epochs", {}).items()}
        if len(self.used_nonces) > self.max_records:
            self.used_nonces = set(list(self.used_nonces)[-self.max_records:])
        self._prune(time.time())

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        self.events = deque(
            (event for event in self.events if float(event["received_at"]) >= cutoff),
            maxlen=self.max_records)
        active = {event["msg_id"] for event in self.events}
        self.seen_ids.intersection_update(active)

    def submit(self, record: dict[str, Any], verifier, received_at: float | None = None) -> dict[str, Any]:
        """Accept only a fresh, signed packet; duplicates and expired packets are rejected."""
        with self._lock:
            now = time.time() if received_at is None else float(received_at)
            self._prune(now)
            msg_id = str(record.get("msg_id", record.get("request_id", "")))
            if not msg_id or msg_id in self.seen_ids:
                return {"accepted": False, "reason": "duplicate_or_missing_id",
                        "quorum": False, "distinct_sources": 0}
            try:
                valid = bool(verifier(record))
            except Exception:
                valid = False
            if not valid:
                return {"accepted": False, "reason": "signature_or_policy_invalid",
                        "quorum": False, "distinct_sources": 0}
            try:
                stamp = datetime.fromisoformat(str(record["ts"]).replace("Z", "+00:00"))
                age = now - stamp.timestamp()
                ttl = int(record["ttl_seconds"])
                if age < -1.0 or age > min(ttl, 86400):
                    raise ValueError("expired")
                severity = str(record["severity"]).upper()
                source = str(record["src_id"])
                nonce = str(record.get("nonce", ""))
                sequence_id = int(record.get("sequence_id", 0))
                source_epoch = str(record.get("source_epoch", ""))
                if (not source or severity not in {"LOW", "MED", "MEDIUM", "HIGH", "CRIT"}
                        or not nonce or sequence_id < 1 or not source_epoch):
                    raise ValueError("missing source identity, nonce, sequence, or epoch")
                fingerprint = self.fingerprint(record)
            except Exception:
                return {"accepted": False, "reason": "invalid_packet_fields",
                        "quorum": False, "distinct_sources": 0}
            last_sequence = self.last_sequence_by_source.get(source, 0)
            previous_epoch = self.source_epochs.get(source)
            if nonce in self.used_nonces:
                return {"accepted": False, "reason": "nonce_replay",
                        "quorum": False, "distinct_sources": 0}
            if sequence_id <= last_sequence:
                return {"accepted": False, "reason": "sequence_replay",
                        "quorum": False, "distinct_sources": 0}
            if previous_epoch is not None and source_epoch < previous_epoch:
                return {"accepted": False, "reason": "stale_source_epoch",
                        "quorum": False, "distinct_sources": 0}
            event = {
                "msg_id": msg_id,
                "src_id": source,
                "nonce": nonce,
                "sequence_id": sequence_id,
                "source_epoch": source_epoch,
                "fingerprint": fingerprint,
                "severity": severity,
                "score": float(record.get("score", record.get("anomaly_score", 0.0))),
                "received_at": now,
                "lrec": record.get("lrec"),
                "manifest_ref": record.get("manifest_ref"),
            }
            old_last_sequence = self.last_sequence_by_source.get(source)
            old_epoch = self.source_epochs.get(source)
            self.events.append(event)
            self.seen_ids.add(msg_id)
            self.used_nonces.add(nonce)
            self.last_sequence_by_source[source] = sequence_id
            self.source_epochs[source] = source_epoch
            if len(self.used_nonces) > self.max_records:
                # Sequence monotonicity is the permanent replay boundary; nonce
                # retention is a bounded defense-in-depth cache.
                self.used_nonces = set(list(self.used_nonces)[-self.max_records:])
            matching = [item for item in self.events
                        if item["fingerprint"] == fingerprint
                        and item["severity"] in {"HIGH", "CRIT"}]
            distinct = sorted({item["src_id"] for item in matching})
            high_priority = severity in {"HIGH", "CRIT"}
            quorum = high_priority and len(distinct) >= self.min_sources
            try:
                self._persist()
            except Exception:
                self.events.pop()
                self.seen_ids.discard(msg_id)
                self.used_nonces.discard(nonce)
                if old_last_sequence is None:
                    self.last_sequence_by_source.pop(source, None)
                else:
                    self.last_sequence_by_source[source] = old_last_sequence
                if old_epoch is None:
                    self.source_epochs.pop(source, None)
                else:
                    self.source_epochs[source] = old_epoch
                self.persistence_error = True
                return {"accepted": False, "reason": "persistence_failure",
                        "quorum": False, "distinct_sources": len(distinct)}
            self.persistence_error = False
            return {
                "accepted": True,
                "reason": "quorum" if quorum else "pending",
                "quorum": quorum,
                "distinct_sources": len(distinct),
                "required_sources": self.min_sources,
                "window_seconds": self.window_seconds,
                "severity": severity,
                "fingerprint": fingerprint,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._prune(time.time())
            return {"queued": len(self.events), "window_seconds": self.window_seconds,
                    "min_sources": self.min_sources}


class MobileSandboxRegistry:
    """Verified, bounded Ghost isolation for MED+ PoO observations."""
    def __init__(self, ttl_seconds: float = 0.050,
                 state_path: str | Path | None = None, signer=None,
                 max_ghosts: int = 4096):
        if ttl_seconds <= 0:
            raise ValueError("sandbox TTL must be positive")
        self.ttl_seconds = float(ttl_seconds)
        self.state_path = Path(state_path).expanduser() if state_path else None
        self.signer = signer
        self.max_ghosts = int(max_ghosts)
        self.ghosts: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        if self.state_path is not None and self.signer is None:
            raise ValueError("Persistent sandbox state requires an Ed25519 signer")
        if self.state_path and self.state_path.exists():
            self._load()

    def _payload(self) -> dict[str, Any]:
        return {"schema": "ARCH_MOBILE_SANDBOX_V1",
                "ttl_seconds": self.ttl_seconds,
                "ghosts": self.ghosts}

    def _persist(self) -> None:
        if self.state_path is None:
            return
        payload = self._payload()
        raw = _canonical(payload)
        _atomic_json_write(self.state_path, {
            "payload": payload,
            "signer_key_id": self.signer.key_id,
            "signature": self.signer.sign_payload(raw),
            "payload_sha256": hashlib.sha256(raw).hexdigest(),
        })

    def _load(self) -> None:
        wrapper = json.loads(self.state_path.read_text(encoding="utf-8"))
        payload = wrapper["payload"]
        raw = _canonical(payload)
        if hashlib.sha256(raw).hexdigest() != wrapper.get("payload_sha256"):
            raise ValueError("Mobile Sandbox state digest mismatch")
        if not self.signer.verify_payload(raw, wrapper["signature"],
                                          wrapper.get("signer_key_id")):
            raise ValueError("Mobile Sandbox state signature invalid")
        if payload.get("schema") != "ARCH_MOBILE_SANDBOX_V1":
            raise ValueError("unsupported Mobile Sandbox state")
        self.ghosts = dict(payload.get("ghosts", {}))
        self._prune(time.time())

    def _prune(self, now: float) -> None:
        self.ghosts = {
            key: value for key, value in self.ghosts.items()
            if float(value.get("expires_at", 0.0)) > now
        }

    def isolate(self, record: dict[str, Any], verifier,
                now: float | None = None) -> dict[str, Any]:
        """Verify PoO before putting a suspect subject into a short-lived Ghost."""
        now = time.time() if now is None else float(now)
        with self._lock:
            try:
                if not verifier(record):
                    return {"isolated": False, "reason": "signature_or_policy_invalid"}
                severity = str(record.get("severity", "LOW")).upper()
                if severity not in {"MED", "MEDIUM", "HIGH", "CRIT"}:
                    return {"isolated": False, "reason": "below_sandbox_threshold"}
                subject = str(record.get("subject", ""))
                if not subject:
                    return {"isolated": False, "reason": "missing_subject"}
                manifest = record.get("manifest_ref", {})
                digest = str(manifest.get("manifest_sha256", ""))
                if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest.lower()):
                    return {"isolated": False, "reason": "invalid_manifest_reference"}
                self._prune(now)
                ghost_id = hashlib.sha256(
                    f"{subject}|{record.get('msg_id')}|{record.get('nonce')}".encode()
                ).hexdigest()
                self.ghosts[ghost_id] = {
                    "subject": subject,
                    "record_hash": record.get("record_hash"),
                    "severity": severity,
                    "created_at": now,
                    "expires_at": now + self.ttl_seconds,
                    "manifest_sha256": digest,
                }
                if len(self.ghosts) > self.max_ghosts:
                    oldest = sorted(self.ghosts, key=lambda k: self.ghosts[k]["created_at"])
                    for key in oldest[:len(self.ghosts) - self.max_ghosts]:
                        self.ghosts.pop(key, None)
                self._persist()
                return {"isolated": True, "ghost_id": ghost_id,
                        "expires_at": now + self.ttl_seconds}
            except Exception as exc:
                return {"isolated": False, "reason": f"sandbox_failure:{type(exc).__name__}"}

    def is_isolated(self, subject: str, now: float | None = None) -> bool:
        now = time.time() if now is None else float(now)
        with self._lock:
            self._prune(now)
            return any(item["subject"] == str(subject) for item in self.ghosts.values())


class NUCLEUSRuntimeSupervisor:
    """Coordinates the six NUCLEUS roles around an executed attention block."""
    def __init__(self, layer_id: int = 0):
        self.layer_id = int(layer_id)
        self.phase0_window = 5
        self.phase0_quorum = 0.60
        state_dir = os.getenv("ARCH_NUCLEUS_STATE_DIR")
        self.state_dir = Path(state_dir).expanduser() if state_dir else None
        self.active_selector_path = None
        if self.state_dir is not None:
            root = self.state_dir
            self.active_selector_path = root / f"tsn_layer_{self.layer_id}.active.json"
            key_path, log_path = self._load_active_key_selector(root)
            self.key_path, self.log_path = key_path, log_path
            self.poo = Ed25519ProofOfObservationLedger(key_path, log_path)
            self.pki = ARCHInternalPKI(root, self.layer_id, self.poo)
            if not self.active_selector_path.exists():
                self._persist_active_key_selector()
            self.cof = COFLifecycleRegistry(
                state_path=root / f"cof_layer_{self.layer_id}.signed.json",
                signer=self.poo)
            self.policy = HLCTCPolicyRegistry(
                manifest_path=root / f"hlctc_layer_{self.layer_id}.signed.json",
                signer=self.poo,
                on_revoke=self.pki.revoke_key)
            self.phase0_cohort = Phase0CohortVerifier(
                window_seconds=5.0, min_sources=3,
                state_path=root / f"phase0_layer_{self.layer_id}.signed.json",
                signer=self.poo)
            self.sandbox_registry = MobileSandboxRegistry(
                ttl_seconds=0.050,
                state_path=root / f"sandbox_layer_{self.layer_id}.signed.json",
                signer=self.poo)
            self.persistence_enabled = True
        else:
            self.key_path = None
            self.log_path = None
            self.poo = Ed25519ProofOfObservationLedger()
            self.pki = None
            self.cof = COFLifecycleRegistry()
            self.policy = HLCTCPolicyRegistry()
            self.phase0_cohort = Phase0CohortVerifier()
            self.sandbox_registry = MobileSandboxRegistry()
            self.persistence_enabled = False
        self.last_poo_hash: str | None = None
        self.signed_events = 0
        self.last_severity = "LOW"
        self.rotation_error: str | None = None

    def _load_active_key_selector(self, root: Path) -> tuple[Path, Path]:
        selector = self.active_selector_path
        default_key = root / f"tsn_layer_{self.layer_id}.ed25519"
        default_log = root / f"tsn_layer_{self.layer_id}.poo.jsonl"
        if selector is None or not selector.exists():
            return default_key, default_log
        wrapper = json.loads(selector.read_text(encoding="utf-8"))
        payload = wrapper["payload"]
        if payload.get("schema") != "ARCH_TSN_ACTIVE_KEY_V1":
            raise ValueError("invalid TSN active-key selector schema")
        if int(payload.get("layer_id", -1)) != self.layer_id:
            raise ValueError("TSN active-key selector layer mismatch")
        root_key_path = root / "root_hlctc.ed25519"
        raw = root_key_path.read_bytes()
        if len(raw) != 32:
            raise ValueError("invalid root-HLCTC private key")
        root_key = Ed25519PrivateKey.from_private_bytes(raw)
        signature = base64.b64decode(wrapper["signature_root"], validate=True)
        root_key.public_key().verify(signature, _canonical(payload))
        key_name, log_name = str(payload["key_file"]), str(payload["log_file"])
        if Path(key_name).name != key_name or Path(log_name).name != log_name:
            raise ValueError("TSN selector paths must be local file names")
        key_path, log_path = root / key_name, root / log_name
        if not key_path.is_file():
            raise FileNotFoundError("TSN active-key selector points to a missing private key")
        # A freshly rotated ledger has a key immediately; its append-only journal
        # is created lazily on the first PoO. Materialize the empty journal so the
        # selector points only to stable, existing files.
        if not log_path.exists():
            fd = os.open(log_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
        if not log_path.is_file():
            raise FileNotFoundError("TSN active-key selector points to a missing journal")
        return key_path, log_path

    def _persist_active_key_selector(self) -> None:
        if self.state_dir is None or self.pki is None or self.active_selector_path is None:
            return
        payload = {
            "schema": "ARCH_TSN_ACTIVE_KEY_V1",
            "layer_id": self.layer_id,
            "key_file": self.key_path.name,
            "log_file": self.log_path.name,
            "key_id": self.poo.key_id,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        }
        signature = base64.b64encode(self.pki.root_key.sign(_canonical(payload))).decode("ascii")
        _atomic_json_write(self.active_selector_path, {
            "payload": payload, "signature_root": signature,
        })

    def rotate_tsn_key(self) -> str:
        """Rotate the TSN key; retain the prior trust bucket for a hard 72-hour window."""
        if not self.persistence_enabled or self.state_dir is None:
            raise RuntimeError("automatic TSN key rotation requires persistent NUCLEUS state")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        new_key_path = self.state_dir / f"tsn_layer_{self.layer_id}_{stamp}.ed25519"
        new_log_path = self.state_dir / f"tsn_layer_{self.layer_id}_{stamp}.poo.jsonl"
        old_objects = (self.poo, self.pki, self.cof.signer, self.policy.signer,
                       self.phase0_cohort.signer, self.sandbox_registry.signer,
                       self.policy.on_revoke, self.key_path, self.log_path)
        managed_paths = [
            self.cof.state_path, self.policy.manifest_path,
            self.phase0_cohort.state_path, self.sandbox_registry.state_path,
            self.active_selector_path, self.pki.manifest_path,
        ]
        old_bytes = {p: p.read_bytes() for p in managed_paths if p and p.exists()}
        new_poo = Ed25519ProofOfObservationLedger(new_key_path, new_log_path)
        new_pki = ARCHInternalPKI(self.state_dir, self.layer_id, new_poo)
        try:
            self.poo = new_poo
            self.pki = new_pki
            self.key_path, self.log_path = new_key_path, new_log_path
            self.cof.signer = new_poo
            self.policy.signer = new_poo
            self.policy.on_revoke = new_pki.revoke_key
            self.phase0_cohort.signer = new_poo
            self.sandbox_registry.signer = new_poo
            self.cof._persist()
            self.policy._persist()
            self.phase0_cohort._persist()
            self.sandbox_registry._persist()
            self._persist_active_key_selector()
        except Exception:
            (self.poo, self.pki, self.cof.signer, self.policy.signer,
             self.phase0_cohort.signer, self.sandbox_registry.signer,
             self.policy.on_revoke, self.key_path, self.log_path) = old_objects
            for path, raw in old_bytes.items():
                _atomic_json_write(path, json.loads(raw.decode("utf-8")))
            for path in (new_key_path, new_log_path):
                try:
                    path.unlink(missing_ok=True)
                except Exception:
                    pass
            raise
        self.last_poo_hash = None
        self.signed_events = 0
        self.rotation_error = None
        return self.poo.key_id

    def ensure_tsn_rotation(self) -> bool:
        if self.pki is None or not self.pki.rotation_due():
            return False
        try:
            self.rotate_tsn_key()
            return True
        except Exception as exc:
            self.rotation_error = f"{type(exc).__name__}: {exc}"
            return False

    def phase0_cohort_vote(self, risk):
        import torch
        import torch.nn.functional as F
        # The current learned TSN score is calibrated per layer; Phase-0 cohort
        # requires critical (>0.92) observations in a local majority, not merely
        # the globally high but normal baseline risk level.
        flags = (risk >= 0.92).to(risk.dtype).unsqueeze(1)
        sequence = int(risk.size(-1))
        if sequence < 1:
            return torch.zeros_like(risk, dtype=torch.bool)
        # Use an odd centered window no wider than the available sequence.
        # Even short sequences therefore retain a meaningful neighborhood.
        window = min(self.phase0_window, sequence if sequence % 2 else sequence - 1)
        window = max(1, int(window))
        if window == 1:
            local_fraction = flags.squeeze(1)
        else:
            pad = window // 2
            padded_flags = F.pad(flags, (pad, pad))
            valid = torch.ones_like(flags)
            padded_valid = F.pad(valid, (pad, pad))
            positive_count = F.avg_pool1d(
                padded_flags, kernel_size=window, stride=1) * window
            valid_count = F.avg_pool1d(
                padded_valid, kernel_size=window, stride=1) * window
            local_fraction = (positive_count / valid_count.clamp_min(1.0)).squeeze(1)
        return (risk >= 0.92) & (local_fraction >= self.phase0_quorum)

    @staticmethod
    def severity_for(score: float) -> str:
        if score >= 0.75: return "CRIT"
        if score >= 0.50: return "HIGH"
        if score >= 0.25: return "MED"
        return "LOW"

    def review(self, risk, phase0_alarm, quarantine, integrity_alarm,
               beam_alarm, subspace_alarm, memory_alarm: bool = False) -> dict[str, Any]:
        """Create evidence, isolate verified Ghosts and submit Phase-0 cohort packets."""
        import torch
        rotated = self.ensure_tsn_rotation()
        all_flags = (
            phase0_alarm | quarantine | integrity_alarm | beam_alarm | subspace_alarm
        )
        has_alarm = bool(all_flags.any().detach().cpu()) or bool(memory_alarm)
        finite_risk = torch.nan_to_num(risk.detach().float(), nan=1.0, posinf=1.0, neginf=1.0)
        local = float(finite_risk.max().cpu()) if finite_risk.numel() else 0.0
        context = float(finite_risk.mean().cpu()) if finite_risk.numel() else 0.0
        history = getattr(self, "_history_score", context)
        score = 0.60 * local + 0.25 * context + 0.15 * history
        self._history_score = 0.90 * history + 0.10 * context
        severity = self.severity_for(score)
        action = "ALLOW"
        if has_alarm:
            action = "FAILSOFT_FALLBACK"
        if bool(quarantine.any().detach().cpu()) or bool(memory_alarm):
            action = "ISOLATE_AND_FALLBACK"
        self.last_severity = severity
        proof_hash = None
        force_fallback = bool(self.rotation_error)
        cohort_result = {"accepted": False, "reason": "no_anomaly",
                         "quorum": False, "distinct_sources": 0}
        sandbox_result = {"isolated": False, "reason": "no_anomaly"}
        if has_alarm and not self.rotation_error:
            flags = {
                "phase0": int(phase0_alarm.sum().detach().cpu()),
                "quarantine": int(quarantine.sum().detach().cpu()),
                "integrity": int(integrity_alarm.sum().detach().cpu()),
                "beam": int(beam_alarm.sum().detach().cpu()),
                "subspace": int(subspace_alarm.sum().detach().cpu()),
                "memory_budget_alarm": bool(memory_alarm),
            }
            try:
                record = self.poo.issue(
                    module="NUCLEUS-6", layer=self.layer_id, score=score,
                    local_score=local, context_score=context, history_score=history,
                    severity=severity, action=action, flags=flags,
                    key_certificate=(self.pki.tsn_certificate if self.pki is not None else None))
                verifier = (lambda item: self.pki.verify_poo_record(item)) if self.pki is not None else self.poo.verify
                pki_valid = bool(verifier(record))
                if not self.poo.verify(record) or not pki_valid:
                    force_fallback = True
                else:
                    self.signed_events += 1
                    proof_hash = record["record_hash"]
                    self.last_poo_hash = proof_hash
                    cohort_result = self.phase0_cohort.submit(record, verifier)
                    if severity in {"MED", "MEDIUM", "HIGH", "CRIT"}:
                        sandbox_result = self.sandbox_registry.isolate(record, verifier)
                    if not sandbox_result.get("isolated", False) and severity in {"HIGH", "CRIT"}:
                        # Signature verification or sandbox persistence failure is fail-closed.
                        if sandbox_result.get("reason", "").startswith("sandbox_failure"):
                            force_fallback = True
                    if cohort_result.get("quorum"):
                        action = "ISOLATE_AND_FALLBACK"
            except Exception:
                force_fallback = True
        elif has_alarm and self.rotation_error:
            force_fallback = True
        return {
            "force_fallback": force_fallback,
            "score": score,
            "severity": severity,
            "action": action,
            "signed_event": proof_hash is not None,
            "proof_hash": proof_hash,
            "key_rotated": rotated,
            "rotation_error": self.rotation_error,
            "phase0_cohort": cohort_result,
            "mobile_sandbox": sandbox_result,
            "policy_version": self.policy.version,
            "cof_states": self.cof.snapshot(),
        }
