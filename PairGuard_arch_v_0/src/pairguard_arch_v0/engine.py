from __future__ import annotations
from collections import defaultdict
from typing import Iterable
from .core import ObservationEvent,ObservationStatus,facet_fingerprint,ContractError,PROBES

POSITIVE={"external_site.activity","pairing.unexpected_prompt","pairing.user_approved",
          "account.device_notification","account.reregistration"}
class PairGuardEngine:
    """Evidence-first decision aid. Never makes a security-clearance claim."""
    def assess(self,events:Iterable[ObservationEvent],context:dict|None=None)->dict:
        rows=[e.validate() for e in events]
        if not rows: return {"status":"INCONCLUSIVE","reasons":["NO_OBSERVATIONS"],"security_clearance":False}
        sessions={(e.session_id,e.account_ref) for e in rows}
        if len(sessions)!=1: raise ContractError("a single assessment cannot merge sessions or account references")
        seq=[e.sequence for e in rows]
        if len(seq)!=len(set(seq)): raise ContractError("duplicate sequence number")
        rows=sorted(rows,key=lambda x:x.sequence)
        gaps=[n for n in range(rows[0].sequence,rows[-1].sequence+1) if n not in set(seq)]
        certain=[e for e in rows if e.status==ObservationStatus.OBSERVED and e.uncertainty=="NONE_REPORTED"]
        positives=[e for e in certain if e.probe_id in POSITIVE and e.value=="OBSERVED"]
        unknown=[e for e in rows if e.status!=ObservationStatus.OBSERVED or e.uncertainty!="NONE_REPORTED"]
        fp=facet_fingerprint(rows,context or {})
        if positives:
            status="CRITICAL_REVIEW_REQUIRED" if any(e.probe_id in {"pairing.user_approved","account.reregistration"} for e in positives) else "HIGH_REVIEW_REQUIRED"
            reasons=[f"CERTAIN_REPORTED_SIGNAL:{e.probe_id}" for e in positives]
        elif unknown or gaps:
            status="INCONCLUSIVE"; reasons=[]
            if unknown: reasons.append("INCOMPLETE_OR_UNCERTAIN_OBSERVATIONS")
            if gaps: reasons.append("SEQUENCE_GAPS")
        else:
            status="NO_ANOMALY_OBSERVED"; reasons=["NO_POSITIVE_SIGNAL_IN_PROVIDED_OBSERVATIONS"]
        return {"status":status,"reasons":reasons,"security_clearance":False,
                "observations":len(rows),"certain_observations":len(certain),"unknown_or_uncertain":len(unknown),
                "sequence_gaps":gaps,"fingerprint":fp,
                "notice":"NO_ANOMALY_OBSERVED is not a statement that an account/device is secure."}
