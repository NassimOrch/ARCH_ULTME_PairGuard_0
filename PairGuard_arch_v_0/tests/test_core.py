from datetime import datetime,timezone
import pytest
from pairguard_arch_v0.core import *
from pairguard_arch_v0.engine import PairGuardEngine

def ev(pid="devices.linked_inventory",status=ObservationStatus.OBSERVED,value="NONE_REPORTED",seq=1,unc="NONE_REPORTED"):
    now=datetime.now(timezone.utc).isoformat()
    return ObservationEvent("event_0001","session_001",seq,"a"*32,pid,status,value,unc,now,now,"OWNER",{"platform":"android"}).validate()

def test_unknown_is_not_coerced_to_negative():
    e=ev(status=ObservationStatus.UNKNOWN,value=None)
    fp=facet_fingerprint([e],{})
    assert fp["facets"]["inventory"]["devices.linked_inventory"]["status"]=="UNKNOWN"
    assert fp["facets"]["inventory"]["devices.linked_inventory"]["value"] is None

def test_fingerprint_refuses_mixed_contexts():
    a=ev()
    b=ObservationEvent("event_0002","session_001",2,"a"*32,"platform.notice",ObservationStatus.OBSERVED,"NONE_REPORTED","NONE_REPORTED",
       a.observed_at,a.captured_at,"OWNER",{"platform":"ios"})
    with pytest.raises(ContractError): facet_fingerprint([a,b],{})

def test_minimax_does_not_execute_probe():
    p1="devices.linked_inventory"; p2="platform.notice"
    h=[{p1:"NONE_REPORTED",p2:"NONE_REPORTED"},{p1:"PRESENT",p2:"NONE_REPORTED"},{p1:"PRESENT",p2:"OBSERVED"}]
    r=select_minimax_probe(h,{p1:1,p2:1},[p1,p2])
    assert r["selected_probe"]==p1 and r["executes"] is False

def test_non_identifiable_property():
    r=property_identifiable([{"status":"safe"},{"status":"unsafe"}],"status")
    assert not r["identifiable"] and r["status"]=="NON_IDENTIFIABLE"

def test_incomplete_events_remain_inconclusive():
    r=PairGuardEngine().assess([ev(status=ObservationStatus.UNKNOWN,value=None)])
    assert r["status"]=="INCONCLUSIVE" and r["security_clearance"] is False

def test_no_anomaly_is_not_clearance():
    r=PairGuardEngine().assess([ev()])
    assert r["status"]=="NO_ANOMALY_OBSERVED"
    assert r["security_clearance"] is False

def test_observed_signal_requires_review():
    r=PairGuardEngine().assess([ev("pairing.unexpected_prompt",value="OBSERVED")])
    assert r["status"]=="HIGH_REVIEW_REQUIRED"
