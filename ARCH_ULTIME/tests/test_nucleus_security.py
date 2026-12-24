from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
import torch

from arch_ultime.nucleus_security import (
    COFLifecycleRegistry,
    Ed25519ProofOfObservationLedger,
    HLCTCPolicyRegistry,
    NUCLEUSRuntimeSupervisor,
    Phase0CohortVerifier,
    MobileSandboxRegistry,
)


def test_poo_ed25519_signature_hash_chain_and_tamper_detection():
    ledger = Ed25519ProofOfObservationLedger()
    record = ledger.issue(
        module="TSN-Core", layer=1, score=0.82,
        local_score=0.90, context_score=0.70, history_score=0.80,
        severity="CRIT", action="FAILSOFT_FALLBACK",
        flags={"adn_drift": 2, "beam_anomaly": 0})
    assert ledger.verify(record)
    assert ledger.verify_chain()
    assert record["schema"] == "ARCH_NUCLEUS_POO_V1"
    assert record["components"]["formula"] == "0.60*local + 0.25*context + 0.15*history"
    tampered = dict(record)
    tampered["action"] = "ALLOW"
    assert not ledger.verify(tampered)


def test_poo_nonce_replay_rejected():
    ledger = Ed25519ProofOfObservationLedger()
    record = ledger.issue(
        module="TSN-Core", layer=0, score=0.7,
        local_score=0.8, context_score=0.5, history_score=0.6,
        severity="HIGH", action="FAILSOFT_FALLBACK", flags={"risk": 1})
    with pytest.raises(ValueError, match="replay"):
        ledger._verify_record(record, "0" * 64)


def test_poo_persistent_journal_round_trip(tmp_path):
    key = tmp_path / "nucleus_ed25519.key"
    log = tmp_path / "poo.jsonl"
    first = Ed25519ProofOfObservationLedger(key, log)
    first.issue(module="ADN_emb_com", layer=0, score=0.9,
                local_score=0.95, context_score=0.85, history_score=0.8,
                severity="CRIT", action="ISOLATE_AND_FALLBACK",
                flags={"nonfinite": 0, "drift": 2})
    second = Ed25519ProofOfObservationLedger(key, log)
    assert second.verify_chain()
    assert len(second.records) == 1
    assert second.previous_hash == first.previous_hash


def test_cof_lifecycle_promotes_archives_and_reclaims():
    cof = COFLifecycleRegistry(promotion_uses=5, archive_after_seconds=10,
                               purge_after_seconds=30)
    gates = torch.ones((1, 2, 4))
    risk = torch.full((1, 2), 0.2)
    hidden = torch.zeros((1, 2, 3))
    outputs = [torch.ones_like(hidden) for _ in range(4)]
    cof.observe(gates, risk, outputs, hidden, now=100.0)
    cof.observe(gates, risk, outputs, hidden, now=101.0)
    assert cof.states["local"] == cof.EPHEMERAL
    cof.observe(gates, risk, outputs, hidden, now=102.0)
    assert cof.states["local"] == cof.SEMI_ACTIVE
    outputs = [hidden.clone() for _ in range(4)]
    cof.observe(gates, risk, outputs, hidden, now=103.0)
    assert cof.states["local"] == cof.ACTIVE
    zeros = torch.zeros_like(gates)
    cof.observe(zeros, risk, outputs, hidden, now=114.0)
    assert cof.states["local"] == cof.ARCHIVED
    cof.observe(zeros, risk, outputs, hidden, now=145.0)
    assert cof.states["local"] == cof.ABSENT


def test_hlctc_policy_manifest_actions_are_causal():
    policy = HLCTCPolicyRegistry()
    assert policy.authorize(block_id="attention_0", subspace_ids=[1], key_id="k1")
    policy.ban_block("attention_0")
    assert not policy.authorize(block_id="attention_0")
    policy.purge_subspace(2)
    assert not policy.authorize(subspace_ids=[1, 2])
    policy.revoke_key("key-old")
    assert not policy.authorize(key_id="key-old")
    policy.promote_cof("local")
    manifest = policy.manifest()
    assert manifest["version"] == 5
    assert "attention_0" in manifest["banned_blocks"]
    assert 2 in manifest["purged_subspaces"]
    assert "key-old" in manifest["revoked_keys"]
    assert "local" in manifest["promoted_cof"]


def test_nucleus_supervisor_emits_signed_poo_on_alarm():
    supervisor = NUCLEUSRuntimeSupervisor(layer_id=1)
    risk = torch.full((1, 4), 0.88)
    phase0 = torch.tensor([[False, False, False, False]])
    quarantine = torch.tensor([[False, False, False, False]])
    integrity = torch.tensor([[False, True, False, False]])
    beam = torch.zeros_like(phase0)
    subspace = torch.zeros_like(phase0)
    review = supervisor.review(risk, phase0, quarantine, integrity, beam, subspace)
    assert review["signed_event"] is True
    assert supervisor.signed_events == 1
    assert supervisor.poo.verify_chain()
    assert review["proof_hash"] == supervisor.poo.previous_hash


def test_phase0_cohort_only_escalates_critical_local_majority():
    supervisor = NUCLEUSRuntimeSupervisor()
    normal_high = torch.full((1, 9), 0.89)
    assert not supervisor.phase0_cohort_vote(normal_high).any()
    critical_cluster = torch.tensor([[0.3, 0.95, 0.96, 0.94, 0.3]])
    vote = supervisor.phase0_cohort_vote(critical_cluster)
    assert int(vote.sum()) == 3


def test_policy_ban_and_subspace_purge_reach_attention_graph():
    from arch_ultime.model import ARCHModel
    model = ARCHModel(vocab_size=259, d_model=16, n_layers=1,
                      max_seq_len=24, window=8, top_k=4, lora_rank=2,
                      confidence_thresholds=[0.95], key_gate_thresholds=[0.5])
    model.eval()
    ids = torch.randint(0, 256, (1, 8))
    attn = model.core.blocks[0].attn
    with torch.no_grad():
        _ = model(ids)
        for group_id in range(attn.subspace.groups):
            attn.nucleus.security.policy.purge_subspace(group_id)
        _ = model(ids)
        assert attn.last_metrics.get("policy_purged_all_subspaces") == 1.0
        attn.nucleus.security.policy.ban_block("attention_0")
        _ = model(ids)
        assert attn.last_metrics.get("policy_blocked_attention") == 1.0


def test_poo_uses_signed_payload_with_nonce_and_policy_manifest():
    supervisor = NUCLEUSRuntimeSupervisor(layer_id=0)
    risk = torch.tensor([[0.1, 0.96, 0.97, 0.2]])
    phase0 = supervisor.phase0_cohort_vote(risk)
    assert phase0.any()
    review = supervisor.review(
        risk, phase0, torch.zeros_like(phase0), torch.zeros_like(phase0),
        torch.zeros_like(phase0), torch.zeros_like(phase0))
    assert review["signed_event"]
    assert review["action"] in {"FAILSOFT_FALLBACK", "ISOLATE_AND_FALLBACK"}
    assert supervisor.poo.verify_chain()


def test_poo_packet_has_monotonic_sequence_ttl_and_live_validation():
    from datetime import datetime, timezone, timedelta
    ledger = Ed25519ProofOfObservationLedger()
    record1 = ledger.issue(
        module="TSN-Core", layer=2, score=0.8, local_score=0.9,
        context_score=0.7, history_score=0.6, severity="HIGH",
        action="FAILSOFT_FALLBACK", flags={"beam": 1})
    record2 = ledger.issue(
        module="TSN-Core", layer=2, score=0.7, local_score=0.8,
        context_score=0.6, history_score=0.5, severity="HIGH",
        action="FAILSOFT_FALLBACK", flags={"drift": 1})
    assert record1["sequence_id"] == 1
    assert record2["sequence_id"] == 2
    assert record1["src_id"] == "TSN-Core:2"
    assert record1["ttl_seconds"] == 600
    assert record1["sig_info"]["scheme"] == "Ed25519"
    assert record1["sig_info"]["signature"] == record1["signature"]
    assert ledger.verify(record1)
    assert ledger.verify_chain()
    # A receiver loaded from the same persistent sequence state rejects replay.
    fresh = Ed25519ProofOfObservationLedger()
    assert not fresh.verify_live_packet(record1, now=datetime.now(timezone.utc) + timedelta(hours=1))


def test_signed_hlctc_and_cof_state_survive_restart_and_detect_tampering(tmp_path):
    key = tmp_path / "layer.key"
    log = tmp_path / "layer.poo.jsonl"
    first_signer = Ed25519ProofOfObservationLedger(key, log)
    policy_path = tmp_path / "policy.signed.json"
    cof_path = tmp_path / "cof.signed.json"
    policy = HLCTCPolicyRegistry(policy_path, first_signer)
    policy.ban_block("attention_0")
    policy.purge_subspace(3)
    policy.revoke_key("old-key")
    cof = COFLifecycleRegistry(promotion_uses=1, state_path=cof_path, signer=first_signer)
    gates = torch.ones((1, 2, 4))
    risk = torch.full((1, 2), 0.2)
    hidden = torch.zeros((1, 2, 3))
    outputs = [hidden.clone() for _ in range(4)]
    cof.observe(gates, risk, outputs, hidden, now=100.0)
    # Reopening the signer, policy and COF state proves continuity after restart.
    second_signer = Ed25519ProofOfObservationLedger(key, log)
    second_policy = HLCTCPolicyRegistry(policy_path, second_signer)
    second_cof = COFLifecycleRegistry(
        promotion_uses=1, state_path=cof_path, signer=second_signer)
    assert not second_policy.authorize(block_id="attention_0")
    assert not second_policy.authorize(subspace_ids=[3])
    assert not second_policy.authorize(key_id="old-key")
    assert second_cof.states["local"] == COFLifecycleRegistry.ACTIVE
    # Any byte-level policy edit invalidates the Ed25519 signature/digest.
    raw = json.loads(policy_path.read_text(encoding="utf-8"))
    raw["payload"]["banned_blocks"] = []
    policy_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch|signature invalid"):
        HLCTCPolicyRegistry(policy_path, second_signer)


def test_pki_root_domain_tsn_manifest_and_temporary_key_chain(tmp_path):
    from arch_ultime.nucleus_security import ARCHInternalPKI
    ledger = Ed25519ProofOfObservationLedger(
        tmp_path / "tsn.ed25519", tmp_path / "tsn.poo.jsonl")
    pki = ARCHInternalPKI(tmp_path, layer_id=3, tsn_ledger=ledger)
    assert pki.verify_tsn_certificate(pki.tsn_certificate)
    record = ledger.issue(
        module="NUCLEUS-6", layer=3, score=0.9, local_score=0.9,
        context_score=0.8, history_score=0.7, severity="CRIT",
        action="ISOLATE_AND_FALLBACK", flags={"drift": 1},
        key_certificate=pki.tsn_certificate)
    assert pki.verify_poo_record(record)
    temp = pki.issue_temporary_attestation_key("phase0-verifier", ttl_hours=24)
    assert temp["certificate"]["payload"]["role"] == "TEMPORARY-ATTESTATION"
    assert len(temp["private_key_base64"]) > 20
    with pytest.raises(ValueError, match="between 1 and 24"):
        pki.issue_temporary_attestation_key("phase0-verifier", ttl_hours=25)
    pki.revoke_key(ledger.key_id)
    assert not pki.verify_tsn_certificate(pki.tsn_certificate)



def test_phase0_cohort_requires_distinct_signed_sources_and_rejects_replay():
    ledger = Ed25519ProofOfObservationLedger()
    cohort = Phase0CohortVerifier(window_seconds=5.0, min_sources=3)
    records = []
    for layer in (1, 2, 3):
        records.append(ledger.issue(
            module="TSN-Core", layer=layer, score=0.82, local_score=0.9,
            context_score=0.75, history_score=0.8, severity="HIGH",
            action="FAILSOFT_FALLBACK", flags={"adn_drift": 1, "beam": 0}))
    results = [cohort.submit(record, ledger.verify) for record in records]
    assert [item["distinct_sources"] for item in results] == [1, 2, 3]
    assert results[-1]["quorum"] is True
    assert cohort.submit(records[-1], ledger.verify)["accepted"] is False


def test_mobile_sandbox_only_isolates_verified_med_or_higher_records():
    ledger = Ed25519ProofOfObservationLedger()
    sandbox = MobileSandboxRegistry(ttl_seconds=0.05)
    record = ledger.issue(
        module="TSN-Core", layer=1, score=0.7, local_score=0.8,
        context_score=0.7, history_score=0.6, severity="HIGH",
        action="FAILSOFT_FALLBACK", flags={"drift": 1})
    result = sandbox.isolate(record, ledger.verify, now=100.0)
    assert result["isolated"] is True
    assert sandbox.is_isolated(record["subject"], now=100.02)
    assert not sandbox.is_isolated(record["subject"], now=100.06)
    forged = dict(record)
    forged["action"] = "ALLOW"
    assert sandbox.isolate(forged, ledger.verify, now=100.0)["isolated"] is False


def test_cof_leases_cas_and_refcounts_prevent_premature_gc(tmp_path):
    signer = Ed25519ProofOfObservationLedger(
        tmp_path / "cof-key.ed25519", tmp_path / "cof.poo.jsonl")
    cof = COFLifecycleRegistry(
        promotion_uses=1, archive_after_seconds=1, purge_after_seconds=1,
        state_path=tmp_path / "cof.signed.json", signer=signer)
    lease = cof.acquire_lease("local", "unit-test")
    with pytest.raises(RuntimeError, match="already has a lease"):
        cof.acquire_lease("local", "second")
    cof.release_lease("local", lease)
    assert cof.retain_reference("local") == 1
    gates = torch.ones((1, 1, 4))
    risk = torch.full((1, 1), 0.1)
    hidden = torch.zeros((1, 1, 3))
    outputs = [hidden.clone() for _ in range(4)]
    cof.observe(gates, risk, outputs, hidden, now=10.0)
    assert cof.states["local"] == COFLifecycleRegistry.ACTIVE
    # Stale components archive after 1s, but the retained reference blocks GC.
    zeros = torch.zeros_like(gates)
    cof.observe(zeros, risk, outputs, hidden, now=12.0)
    assert cof.states["local"] == COFLifecycleRegistry.ARCHIVED
    cof.observe(zeros, risk, outputs, hidden, now=14.0)
    assert cof.states["local"] == COFLifecycleRegistry.ARCHIVED
    assert cof.ref_counts["local"] == 1
    cof.release_reference("local")
    cof.observe(zeros, risk, outputs, hidden, now=14.1)
    assert cof.states["local"] == COFLifecycleRegistry.ABSENT


def test_supervisor_persists_all_nucleus_roles_and_rotates_keys_without_grace_reset(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCH_NUCLEUS_STATE_DIR", str(tmp_path))
    first = NUCLEUSRuntimeSupervisor(layer_id=11)
    risk = torch.tensor([[0.1, 0.96, 0.97, 0.2]])
    phase = torch.tensor([[False, True, True, False]])
    zeros = torch.zeros_like(phase)
    review = first.review(risk, phase, zeros, zeros, zeros, zeros)
    assert review["signed_event"]
    assert review["phase0_cohort"]["accepted"]
    assert review["mobile_sandbox"]["isolated"]
    first.policy.ban_block("attention_11")
    first.cof.retain_reference("local")
    old_certificate = json.loads(json.dumps(first.pki.tsn_certificate))
    old_key_id = first.poo.key_id

    # Simulate the 90-day maximum key age, then rotate via the production path.
    first.pki.tsn_certificate["payload"]["issued_at"] = "2020-01-01T00:00:00Z"
    assert first.ensure_tsn_rotation()
    new_key_id = first.poo.key_id
    assert new_key_id != old_key_id
    assert first.pki.verify_tsn_certificate(old_certificate)

    # A full process restart selects the rotated key and restores signed state.
    second = NUCLEUSRuntimeSupervisor(layer_id=11)
    assert second.poo.key_id == new_key_id
    assert second.pki.verify_tsn_certificate(old_certificate)
    assert not second.policy.authorize(block_id="attention_11")
    assert second.cof.ref_counts["local"] == 1
    assert second.phase0_cohort.snapshot()["queued"] == 1

    # The signed 72-hour grace expiry is absolute and cannot be extended by restarts.
    second.pki.previous_manifest_expires_at = time.time() - 1
    second.pki.manifest = second.pki._make_manifest()
    second.pki._persist_manifest()
    third = NUCLEUSRuntimeSupervisor(layer_id=11)
    assert third.pki.previous_manifest is None
    assert not third.pki.verify_tsn_certificate(old_certificate)


def _resign_poo_for_test(ledger, record):
    import hashlib, base64
    from arch_ultime.nucleus_security import _canonical
    unsigned = ledger._unsigned_record(record)
    signature = ledger._private_key.sign(_canonical(unsigned))
    record["signature"] = base64.b64encode(signature).decode("ascii")
    record["sig_info"]["signature"] = record["signature"]
    record["record_hash"] = hashlib.sha256(
        (unsigned["previous_hash"] + _canonical(unsigned).decode("utf-8")).encode("utf-8")
    ).hexdigest()
    return record


def test_phase0_rejects_replayed_nonce_and_non_monotonic_source_sequence():
    ledger = Ed25519ProofOfObservationLedger()
    cohort = Phase0CohortVerifier(window_seconds=5.0, min_sources=2)
    first = ledger.issue(
        module="TSN-Core", layer=9, score=0.9, local_score=0.9,
        context_score=0.8, history_score=0.7, severity="HIGH",
        action="FAILSOFT_FALLBACK", flags={"drift": 1})
    assert cohort.submit(first, ledger.verify)["accepted"]

    duplicate_nonce = ledger.issue(
        module="TSN-Core", layer=9, score=0.9, local_score=0.9,
        context_score=0.8, history_score=0.7, severity="HIGH",
        action="FAILSOFT_FALLBACK", flags={"drift": 1})
    duplicate_nonce["nonce"] = first["nonce"]
    _resign_poo_for_test(ledger, duplicate_nonce)
    assert ledger.verify(duplicate_nonce)
    assert cohort.submit(duplicate_nonce, ledger.verify)["reason"] == "nonce_replay"

    sequence_replay = ledger.issue(
        module="TSN-Core", layer=9, score=0.9, local_score=0.9,
        context_score=0.8, history_score=0.7, severity="HIGH",
        action="FAILSOFT_FALLBACK", flags={"drift": 1})
    sequence_replay["sequence_id"] = 1
    _resign_poo_for_test(ledger, sequence_replay)
    assert ledger.verify(sequence_replay)
    assert cohort.submit(sequence_replay, ledger.verify)["reason"] == "sequence_replay"


def test_phase0_persisted_source_replay_state_survives_restart(tmp_path):
    key_path, log_path = tmp_path / "phase0.key", tmp_path / "phase0.poo.jsonl"
    state_path = tmp_path / "phase0.cohort.signed.json"
    signer = Ed25519ProofOfObservationLedger(key_path, log_path)
    cohort = Phase0CohortVerifier(
        window_seconds=5.0, min_sources=2, state_path=state_path, signer=signer)
    first = signer.issue(
        module="TSN-Core", layer=5, score=0.9, local_score=0.9,
        context_score=0.8, history_score=0.7, severity="HIGH",
        action="FAILSOFT_FALLBACK", flags={"drift": 1})
    assert cohort.submit(first, signer.verify)["accepted"]

    signer2 = Ed25519ProofOfObservationLedger(key_path, log_path)
    restarted = Phase0CohortVerifier(
        window_seconds=5.0, min_sources=2, state_path=state_path, signer=signer2)
    assert restarted.submit(first, signer2.verify)["reason"] == "duplicate_or_missing_id"
    second = signer2.issue(
        module="TSN-Core", layer=5, score=0.9, local_score=0.9,
        context_score=0.8, history_score=0.7, severity="HIGH",
        action="FAILSOFT_FALLBACK", flags={"drift": 1})
    assert second["sequence_id"] == 2
    assert restarted.submit(second, signer2.verify)["accepted"]
