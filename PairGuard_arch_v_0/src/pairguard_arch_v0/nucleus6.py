from __future__ import annotations
from dataclasses import dataclass,asdict
from enum import Enum
from datetime import datetime,timezone,timedelta
from threading import RLock
from typing import Mapping,Iterable,Any
import base64, hashlib, json, math, time
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.exceptions import InvalidSignature
from .core import canonical_json,sha256_json,Severity,ContractError

class COFState(str,Enum):
    ABSENT="ABSENT"; EPHEMERAL="EPHEMERAL"; SEMI_ACTIVE="SEMI-ACTIVE"; ACTIVE="ACTIVE"; ARCHIVED="ARCHIVED"

@dataclass(frozen=True)
class TSNResult:
    score: float
    severity: Severity
    local: float
    context: float
    history: float
    def as_dict(self):
        d=asdict(self);d["severity"]=self.severity.value;return d

class TSNCore:
    """Deterministic triage scoring; score is a policy index, not a probability."""
    @staticmethod
    def _unit(x):
        x=float(x)
        if not math.isfinite(x) or not 0<=x<=1: raise ContractError("TSN inputs must be finite values in [0,1]")
        return x
    def evaluate(self,local:float,context:float,history:float)->TSNResult:
        l,c,h=map(self._unit,(local,context,history))
        s=0.60*l+0.25*c+0.15*h
        if s<0.25: sev=Severity.LOW
        elif s<0.50: sev=Severity.MED
        elif s<0.75: sev=Severity.HIGH
        else: sev=Severity.CRIT
        return TSNResult(s,sev,l,c,h)

class MobileSandbox:
    """Logical quarantine registry only; this package does not sandbox an OS process/device."""
    def __init__(self):
        self._items:dict[str,dict[str,Any]]={}; self._lock=RLock()
    def isolate(self,subject_id:str,reason:str,until:float|None=None)->dict:
        if not subject_id or len(subject_id)>128: raise ContractError("subject_id invalid")
        with self._lock:
            self._items[subject_id]={"reason":str(reason)[:500],"isolated_at":time.time(),"until":until,"state":"LOGICAL_QUARANTINE"}
            return dict(self._items[subject_id])
    def release(self,subject_id:str,authorized:bool=False)->bool:
        if not authorized: raise PermissionError("explicit HLCTC authorization required")
        with self._lock: return self._items.pop(subject_id,None) is not None
    def is_isolated(self,subject_id:str)->bool:
        with self._lock:
            item=self._items.get(subject_id)
            if not item: return False
            if item["until"] is not None and time.time()>item["until"]:
                self._items.pop(subject_id,None); return False
            return True
    def snapshot(self):
        with self._lock: return {k:dict(v) for k,v in self._items.items()}

@dataclass(frozen=True)
class PoOPacket:
    packet_id:str
    signer_key_id:str
    created_at:str
    subject_id:str
    signal_type:str
    score:float
    source_event_hash:str
    payload_hash:str
    signature_b64:str

    def body(self):
        return {k:v for k,v in asdict(self).items() if k!="signature_b64"}

    @classmethod
    def sign(cls,private_key,signer_key_id:str,subject_id:str,signal_type:str,score:float,
             source_event_hash:str,payload:Mapping[str,Any],packet_id:str,created_at:str|None=None):
        if not math.isfinite(float(score)) or not 0<=float(score)<=1: raise ContractError("PoO score invalid")
        ph=sha256_json(dict(payload))
        body={"packet_id":packet_id,"signer_key_id":signer_key_id,
              "created_at":created_at or datetime.now(timezone.utc).isoformat(),
              "subject_id":subject_id,"signal_type":signal_type,"score":float(score),
              "source_event_hash":source_event_hash,"payload_hash":ph}
        sig=private_key.sign(bytes.fromhex(sha256_json(body)))
        return cls(**body,signature_b64=base64.b64encode(sig).decode("ascii"))

class Phase0Verifier:
    """Local PoO validation/quorum. It verifies independent trusted key IDs; it does not network."""
    def __init__(self,trusted_public_keys:Mapping[str,bytes],quorum:int=2,max_age_seconds:int=300):
        self.trusted=dict(trusted_public_keys); self.quorum=int(quorum); self.max_age=float(max_age_seconds)
        if self.quorum<1: raise ContractError("quorum must be >=1")
    def verify(self,packets:Iterable[PoOPacket],now:float|None=None)->dict:
        valid=[]; seen=set(); now=now or time.time()
        for p in packets:
            if p.signer_key_id in seen or p.signer_key_id not in self.trusted: continue
            try:
                pub=Ed25519PublicKey.from_public_bytes(self.trusted[p.signer_key_id])
                body=p.body(); pub.verify(base64.b64decode(p.signature_b64,validate=True),bytes.fromhex(sha256_json(body)))
                created=datetime.fromisoformat(p.created_at.replace("Z","+00:00")).timestamp()
                if abs(now-created)>self.max_age: continue
            except (ValueError,TypeError,KeyError,InvalidSignature): continue
            seen.add(p.signer_key_id); valid.append(p)
        subjects={p.subject_id for p in valid}; hashes={p.source_event_hash for p in valid}
        same_context=(len(subjects)<=1 and len(hashes)<=1)
        ok=same_context and len(valid)>=self.quorum
        return {"valid":ok,"valid_signers":sorted(p.signer_key_id for p in valid),
                "valid_count":len(valid),"required_quorum":self.quorum,
                "reason":"QUORUM_MET" if ok else ("INCONSISTENT_PACKET_CONTEXT" if not same_context else "INSUFFICIENT_TRUSTED_SIGNERS"),
                "execution":"LOCAL_ONLY"}

class ADNEmbAuditor:
    """Audits canonical manifests and bounded non-negative projection weights."""
    def audit(self,manifest:Mapping[str,Any],expected_sha256:str|None=None)->dict:
        actual=sha256_json(dict(manifest))
        weights=manifest.get("weights")
        weights_ok=False
        if isinstance(weights,list) and weights:
            try:
                values=[float(x) for x in weights]
                weights_ok=all(math.isfinite(x) and x>=0 for x in values) and abs(sum(values)-1.0)<=1e-6
            except Exception: weights_ok=False
        hash_ok=(expected_sha256 is None or actual==expected_sha256)
        projection_ok=isinstance(manifest.get("projection_id"),str) and bool(manifest.get("projection_id"))
        return {"valid":hash_ok and weights_ok and projection_ok,"manifest_sha256":actual,
                "hash_ok":hash_ok,"weights_ok":weights_ok,"projection_ok":projection_ok}

@dataclass
class COFEntry:
    component_id:str
    state:COFState
    n_use:int
    last_used_at:float
    archived_at:float|None
    lrec:float|None
    risk_score:float|None
    refcount:int
    generation:int
    lease_owner:str|None
    lease_until:float|None

class COFRegistry:
    """Versioned COF lifecycle with CAS generation, lease and reference-count protection."""
    def __init__(self):
        self.entries:dict[str,COFEntry]={}; self._lock=RLock()
    def create_ephemeral(self,component_id:str,now:float|None=None):
        now=now or time.time()
        with self._lock:
            if component_id in self.entries: raise ContractError("COF component already exists")
            self.entries[component_id]=COFEntry(component_id,COFState.EPHEMERAL,0,now,None,None,None,0,1,None,None)
            return asdict(self.entries[component_id])
    def acquire_lease(self,component_id:str,owner:str,ttl:float=10.0,now:float|None=None):
        now=now or time.time()
        with self._lock:
            e=self.entries[component_id]
            if e.lease_until and e.lease_until>now and e.lease_owner!=owner: raise ContractError("COF lease busy")
            e.lease_owner=owner; e.lease_until=now+ttl; e.generation+=1
            return e.generation
    def release_lease(self,component_id:str,owner:str):
        with self._lock:
            e=self.entries[component_id]
            if e.lease_owner!=owner: raise ContractError("COF lease owner mismatch")
            e.lease_owner=None;e.lease_until=None;e.generation+=1
    def use(self,component_id:str,now:float|None=None):
        now=now or time.time()
        with self._lock:
            e=self.entries[component_id]
            if e.state not in {COFState.EPHEMERAL,COFState.SEMI_ACTIVE,COFState.ACTIVE}: raise ContractError("COF not usable")
            e.n_use+=1;e.refcount+=1;e.last_used_at=now;e.generation+=1
            if e.state==COFState.EPHEMERAL and e.n_use>=5: e.state=COFState.SEMI_ACTIVE
            return e.generation
    def release_ref(self,component_id:str):
        with self._lock:
            e=self.entries[component_id]
            if e.refcount<=0: raise ContractError("COF refcount underflow")
            e.refcount-=1;e.generation+=1
    def transition(self,component_id:str,expected_generation:int,target:COFState,*,lrec:float|None=None,
                   risk_score:float|None=None,now:float|None=None,owner:str|None=None):
        now=now or time.time()
        with self._lock:
            e=self.entries[component_id]
            if e.generation!=expected_generation: raise ContractError("COF CAS generation mismatch")
            if owner is None or e.lease_owner!=owner or not e.lease_until or e.lease_until<now:
                raise ContractError("COF transition requires a valid named lease")
            ok=False
            if e.state==COFState.SEMI_ACTIVE and target==COFState.ACTIVE:
                ok=(lrec is not None and math.isfinite(lrec) and lrec<0.12 and risk_score is not None and risk_score<0.50)
            elif e.state==COFState.ACTIVE and target==COFState.ARCHIVED:
                ok=(now-e.last_used_at>=7*86400 and e.refcount==0)
            elif e.state==COFState.ARCHIVED and target==COFState.ABSENT:
                ok=(e.n_use==0 and e.archived_at is not None and now-e.archived_at>30*86400 and e.refcount==0)
            else: ok=False
            if not ok: raise ContractError(f"COF transition {e.state.value}->{target.value} preconditions failed")
            e.state=target;e.lrec=lrec;e.risk_score=risk_score
            if target==COFState.ARCHIVED: e.archived_at=now; e.n_use=0
            e.generation+=1
            return asdict(e)

class HLCTCPolicy:
    def decide(self,tsn:TSNResult,quorum_result:Mapping[str,Any]|None=None)->dict:
        if tsn.severity==Severity.LOW: action="GHOST_LOG"
        elif tsn.severity==Severity.MED: action="LOGICAL_SANDBOX"
        elif tsn.severity==Severity.HIGH: action="PHASE0_VERIFY"
        else: action="REVIEW_AND_PREVENTIVE_QUARANTINE"
        if tsn.severity in {Severity.HIGH,Severity.CRIT} and quorum_result is not None and not quorum_result.get("valid"):
            action="HOLD_FOR_REVIEW"
        return {"severity":tsn.severity.value,"action":action,"score":tsn.score,
                "requires_human_review":tsn.severity in {Severity.HIGH,Severity.CRIT},
                "no_automatic_external_action":True}

class NUCLEUS6:
    def __init__(self,tsn:TSNCore|None=None,sandbox:MobileSandbox|None=None,
                 phase0:Phase0Verifier|None=None,auditor:ADNEmbAuditor|None=None,
                 cof:COFRegistry|None=None,hltc:HLCTCPolicy|None=None):
        self.tsn=tsn or TSNCore();self.sandbox=sandbox or MobileSandbox()
        self.phase0=phase0;self.auditor=auditor or ADNEmbAuditor()
        self.cof=cof or COFRegistry();self.hltc=hltc or HLCTCPolicy()
    def assess(self,subject_id:str,local:float,context:float,history:float,packets:Iterable[PoOPacket]|None=None):
        tsn=self.tsn.evaluate(local,context,history)
        quorum=self.phase0.verify(packets or []) if self.phase0 and packets is not None else None
        decision=self.hltc.decide(tsn,quorum)
        if decision["action"] in {"LOGICAL_SANDBOX","REVIEW_AND_PREVENTIVE_QUARANTINE"}:
            self.sandbox.isolate(subject_id,decision["action"])
        return {"tsn":tsn.as_dict(),"phase0":quorum,"decision":decision,
                "sandboxed":self.sandbox.is_isolated(subject_id)}
