from datetime import datetime,timezone,timedelta
import time, uuid
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization
from pairguard_arch_v0.nucleus6 import *

def test_tsn_weights_and_thresholds():
    r=TSNCore().evaluate(1,0,0)
    assert abs(r.score-.6)<1e-9 and r.severity==Severity.HIGH
    with pytest.raises(Exception): TSNCore().evaluate(2,0,0)

def test_phase0_requires_distinct_signers_and_same_context():
    keys=[Ed25519PrivateKey.generate(),Ed25519PrivateKey.generate()]
    pubs={}
    packets=[]
    for i,k in enumerate(keys):
        pub=k.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw)
        kid=str(i);pubs[kid]=pub
        packets.append(PoOPacket.sign(k,kid,"subject","signal",.8,"b"*64,{"x":1},f"packet-{i}"))
    v=Phase0Verifier(pubs,quorum=2)
    assert v.verify(packets)["valid"]
    assert not v.verify(packets[:1])["valid"]

def test_sandbox_is_logical_and_release_requires_authority():
    s=MobileSandbox();s.isolate("x","triage")
    assert s.is_isolated("x")
    with pytest.raises(PermissionError): s.release("x")
    assert s.release("x",authorized=True)

def test_adn_auditor_checks_weights():
    a=ADNEmbAuditor().audit({"projection_id":"p1","weights":[.2,.8]})
    b=ADNEmbAuditor().audit({"projection_id":"p1","weights":[.2,.7]})
    assert a["valid"] and not b["weights_ok"]

def test_cof_lease_cas_refcount_and_lifecycle():
    r=COFRegistry(); now=time.time()
    r.create_ephemeral("c",now)
    for _ in range(5): r.use("c",now+1)
    for _ in range(5): r.release_ref("c")
    gen=r.acquire_lease("c","owner",ttl=100000,now=now+2)
    r.transition("c",gen,COFState.ACTIVE,lrec=.1,risk_score=.2,now=now+2,owner="owner")
    r.release_lease("c","owner")
    gen=r.acquire_lease("c","owner",ttl=100000,now=now+8*86400)
    r.transition("c",gen,COFState.ARCHIVED,now=now+8*86400,owner="owner")
    r.release_lease("c","owner")
    gen=r.acquire_lease("c","owner",ttl=100000,now=now+39*86400)
    r.transition("c",gen,COFState.ABSENT,now=now+39*86400,owner="owner")
    assert r.entries["c"].state==COFState.ABSENT

def test_cof_blocks_stale_generation():
    r=COFRegistry();r.create_ephemeral("c")
    with pytest.raises(ContractError):
        r.transition("c",999,COFState.SEMI_ACTIVE)
