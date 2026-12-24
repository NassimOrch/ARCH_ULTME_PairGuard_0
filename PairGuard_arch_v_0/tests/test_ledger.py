import json
import pytest
from pathlib import Path
from pairguard_arch_v0.ledger import *
from pairguard_arch_v0.core import ObservationStatus

def payload(status="UNKNOWN",value=None):
    from datetime import datetime,timezone
    now=datetime.now(timezone.utc).isoformat()
    return {"event_id":"event_0001","session_id":"session_001","sequence":1,"account_ref":"a"*32,
      "probe_id":"devices.linked_inventory","status":status,"value":value,"uncertainty":"UNKNOWN",
      "observed_at":now,"captured_at":now,"source":"OWNER","context":{"platform":"android"}}

def test_ed25519_chain_and_external_checkpoint(tmp_path):
    w=init_workspace(tmp_path/"ws")
    append_record(w,"observation",payload())
    assert verify_ledger(w)["valid"]
    cp=tmp_path/"offline_checkpoint.json"
    create_checkpoint(w,cp)
    assert verify_checkpoint(w,cp)["valid"]
    # Simulate truncation below the saved checkpoint.
    (w/"evidence/ledger.jsonl").write_text("",encoding="utf-8")
    with pytest.raises(IntegrityError): verify_checkpoint(w,cp)

def test_duplicate_event_rejected(tmp_path):
    w=init_workspace(tmp_path/"ws")
    append_record(w,"observation",payload())
    with pytest.raises(LedgerError): append_record(w,"observation",payload())

def test_tampering_detected(tmp_path):
    w=init_workspace(tmp_path/"ws")
    append_record(w,"observation",payload())
    f=w/"evidence/ledger.jsonl"
    row=json.loads(f.read_text())
    row["payload"]["probe_id"]="platform.notice"
    f.write_text(json.dumps(row)+"\n")
    with pytest.raises(IntegrityError): verify_ledger(w)

def test_observation_validation_at_ledger_boundary(tmp_path):
    w=init_workspace(tmp_path/"ws")
    bad=payload(status="OBSERVED",value="ARBITRARY")
    with pytest.raises(LedgerError): append_record(w,"observation",bad)


def test_account_reference_is_stable_and_workspace_scoped(tmp_path):
    a=init_workspace(tmp_path/"a")
    b=init_workspace(tmp_path/"b")
    ra=account_reference(a,"owner-local")
    assert len(ra)==32
    assert ra==account_reference(a,"owner-local")
    assert ra!=account_reference(b,"owner-local")
    with pytest.raises(LedgerError): account_reference(a,"")
