from __future__ import annotations
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Mapping, Iterable
from datetime import datetime, timezone
import hashlib, json, math, re

class ContractError(ValueError): pass

class ObservationStatus(str, Enum):
    OBSERVED="OBSERVED"
    PARTIAL="PARTIAL"
    UNKNOWN="UNKNOWN"
    UNAVAILABLE="UNAVAILABLE"
    ERROR="ERROR"
    SKIPPED="SKIPPED"
    REDACTED="REDACTED"

class Severity(str, Enum):
    LOW="LOW"
    MED="MED"
    HIGH="HIGH"
    CRIT="CRIT"

@dataclass(frozen=True)
class ProbeSpec:
    probe_id: str
    facet: str
    scale: int
    allowed_values: tuple[str, ...]
    effect: str = "observe_user_visible_state"

PROBES: dict[str, ProbeSpec] = {
    "devices.linked_inventory": ProbeSpec("devices.linked_inventory","inventory",0,("NONE_REPORTED","PRESENT","UNKNOWN")),
    "external_site.activity": ProbeSpec("external_site.activity","interaction",2,("NONE_REPORTED","OBSERVED","UNKNOWN")),
    "pairing.unexpected_prompt": ProbeSpec("pairing.unexpected_prompt","interaction",2,("NONE_REPORTED","OBSERVED","UNKNOWN")),
    "pairing.user_approved": ProbeSpec("pairing.user_approved","account",1,("NONE_REPORTED","OBSERVED","UNKNOWN")),
    "account.device_notification": ProbeSpec("account.device_notification","account",1,("NONE_REPORTED","OBSERVED","UNKNOWN")),
    "account.reregistration": ProbeSpec("account.reregistration","account",1,("NONE_REPORTED","OBSERVED","UNKNOWN")),
    "platform.notice": ProbeSpec("platform.notice","context",1,("NONE_REPORTED","OBSERVED","UNKNOWN")),
    "evidence.provenance": ProbeSpec("evidence.provenance","provenance",1,("OWNER_RECORDED","WITNESS_RECORDED","UNVERIFIED")),
}
FORBIDDEN_EFFECTS = {
    "network_access","account_login","read_messages","read_contacts","decode_qr",
    "read_otp","read_pairing_code","extract_token","control_device","modify_account",
    "send_message","third_party_access"
}

@dataclass(frozen=True)
class ObservationEvent:
    event_id: str
    session_id: str
    sequence: int
    account_ref: str
    probe_id: str
    status: ObservationStatus
    value: Any
    uncertainty: str
    observed_at: str
    captured_at: str
    source: str
    context: Mapping[str, str]

    def validate(self) -> "ObservationEvent":
        if not re.fullmatch(r"[0-9a-f]{32}", self.account_ref):
            raise ContractError("account_ref must be a 32-character lowercase pseudonym")
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", self.session_id):
            raise ContractError("session_id format invalid")
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", self.event_id):
            raise ContractError("event_id format invalid")
        if not isinstance(self.sequence,int) or isinstance(self.sequence,bool) or self.sequence < 1:
            raise ContractError("sequence must be a positive integer")
        if self.probe_id not in PROBES:
            raise ContractError("unknown probe")
        if self.source not in {"OWNER","WITNESS","SYSTEM_IMPORT"}:
            raise ContractError("source must be OWNER, WITNESS or SYSTEM_IMPORT")
        if self.uncertainty not in {"NONE_REPORTED","LOW","MEDIUM","HIGH","UNKNOWN"}:
            raise ContractError("uncertainty value invalid")
        for stamp in (self.observed_at,self.captured_at):
            try:
                dt=datetime.fromisoformat(stamp.replace("Z","+00:00"))
            except Exception as exc:
                raise ContractError("timestamps must be ISO-8601") from exc
            if dt.tzinfo is None:
                raise ContractError("timestamps must include timezone")
        spec=PROBES[self.probe_id]
        if self.status in (ObservationStatus.OBSERVED,ObservationStatus.PARTIAL):
            if self.value is None:
                raise ContractError("OBSERVED/PARTIAL require a typed value")
            if not isinstance(self.value,str) or self.value not in spec.allowed_values:
                raise ContractError("value not allowed by probe contract")
        elif self.value is not None:
            raise ContractError("non-observed statuses must preserve value=null")
        if not isinstance(self.context,Mapping) or set(self.context)-{"platform","app_version","locale","capture_method"}:
            raise ContractError("context contains unsupported fields")
        if any(not isinstance(k,str) or not isinstance(v,str) for k,v in self.context.items()):
            raise ContractError("context must be string-to-string")
        return self

    def to_dict(self) -> dict[str,Any]:
        d=asdict(self); d["status"]=self.status.value
        return d

def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",",":"), allow_nan=False)

def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()

def facet_fingerprint(events: Iterable[ObservationEvent], context: Mapping[str,str]) -> dict[str,Any]:
    """Build a context-scoped, multi-facet fingerprint; unknown values remain unknown."""
    rows=[e.validate() for e in events]
    if not rows:
        return {"schema":"pgafp-v0","context":dict(context),"facets":{},"status":"INCONCLUSIVE"}
    contexts={canonical_json(dict(e.context)) for e in rows}
    if len(contexts)>1:
        raise ContractError("do not merge observations from different contexts")
    latest={}
    for e in sorted(rows,key=lambda z:(z.sequence,z.captured_at)):
        latest[e.probe_id]=e
    facets={}
    for facet in ("inventory","interaction","account","context","provenance"):
        items={}
        for pid,e in sorted(latest.items()):
            spec=PROBES[pid]
            if spec.facet!=facet: continue
            if e.status==ObservationStatus.OBSERVED and e.uncertainty=="NONE_REPORTED":
                items[pid]={"scale":spec.scale,"status":"OBSERVED","value":e.value}
            else:
                items[pid]={"scale":spec.scale,"status":e.status.value,"value":None}
        if items: facets[facet]=items
    body={"schema":"pgafp-v0","context":dict(context),"facets":facets}
    body["fingerprint_sha256"]=sha256_json(body)
    body["status"]="OBSERVATIONS_PRESENT"
    return body

def property_identifiable(compatible_hypotheses: Iterable[Mapping[str,Any]], property_key: str) -> dict[str,Any]:
    hs=list(compatible_hypotheses)
    if not hs:
        return {"identifiable":False,"status":"NO_COMPATIBLE_HYPOTHESES","values":[]}
    vals=[]
    for h in hs:
        vals.append(h.get(property_key,{"UNSPECIFIED":True}))
    unique={canonical_json(v) for v in vals}
    return {"identifiable":len(unique)==1 and "UNSPECIFIED" not in unique,
            "status":"IDENTIFIABLE" if len(unique)==1 and "UNSPECIFIED" not in unique else "NON_IDENTIFIABLE",
            "values":vals}

def select_minimax_probe(hypotheses: list[Mapping[str,Any]], costs: Mapping[str,float],
                         permitted: Iterable[str]) -> dict[str,Any]:
    """Deterministic minimax refinement. It ranks probes; it never executes them."""
    if not 1 <= len(hypotheses) <= 128:
        raise ContractError("hypothesis set must contain 1..128 items")
    choices=[]
    for pid in sorted(set(permitted)):
        if pid not in PROBES: continue
        cost=float(costs.get(pid,1.0))
        if not math.isfinite(cost) or cost<=0: raise ContractError("probe costs must be finite and positive")
        outcomes={}
        complete=True
        for h in hypotheses:
            pred=h.get(pid)
            if not isinstance(pred,str):
                complete=False; break
            outcomes.setdefault(pred,0); outcomes[pred]+=1
        if not complete or len(outcomes)<=1: continue
        worst=max(outcomes.values())
        gain=(len(hypotheses)-worst)/cost
        choices.append((gain,pid,worst,outcomes,cost))
    if not choices:
        return {"status":"NO_SEPARATING_PROBE","selected_probe":None,"executes":False}
    gain,pid,worst,outcomes,cost=sorted(choices,key=lambda x:(-x[0],x[1]))[0]
    return {"status":"PROBE_SELECTED","selected_probe":pid,"worst_case_remaining":worst,
            "outcomes":outcomes,"cost":cost,"gain_per_cost":gain,"executes":False}
