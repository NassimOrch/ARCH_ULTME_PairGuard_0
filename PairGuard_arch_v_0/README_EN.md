# PairGuard_arch_v_0

**Version 0.1.0 — local research and review-assistance prototype**

PairGuard_arch_v_0 is a local, deterministic, typed-evidence engine. It helps structure human observations, preserve unknown states, compare multi-facet fingerprints, and orchestrate a NUCLEUS-6-inspired hierarchical review.

## What it does

- Validates human observations against strict data contracts.
- Preserves `OBSERVED`, `PARTIAL`, `UNKNOWN`, `UNAVAILABLE`, `ERROR`, `SKIPPED` and `REDACTED` without turning missing information into negative evidence.
- Builds fingerprints across inventory, interaction, account, context and provenance.
- Reports whether a property is identifiable over the compatible hypothesis set.
- Ranks permitted manual probes using a deterministic minimax rule; it never executes them.
- Stores events in a local SHA-256 hash-chained, Ed25519-signed ledger with replay protection, write locking and externally stored checkpoints.
- Implements the six NUCLEUS-6 roles at an experimental local level: TSN-Core, logical Mobile Sandbox quarantine, Phase-0 trusted-key quorum verification, COF lifecycle with lease/CAS/refcount, ADN_emb_com manifest auditor and HLCTC policy.

## What it does not do

It does not connect to WhatsApp/Meta or the Internet, read messages or contacts, scan QR codes, collect OTPs, access accounts or control devices. It cannot independently confirm a real compromise, block a link or certify that an account is secure. The signature attests local integrity after data entry; it does not prove that a human observation is true.

`NO_ANOMALY_OBSERVED` is **not** a security guarantee.

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pip install pytest
```

Cryptographic dependency: `cryptography` (Ed25519).

## End-to-end use

### 1. Initialize a local workspace

```bash
pairguard-arch init ./workspace_pg
```

The workspace contains a local Ed25519 key pair, a pseudonymization salt, `workspace.json` and `evidence/ledger.jsonl`. Protect the private key; never publish it. This local key is not an enterprise PKI.

### 2. Prepare a manual observation

Create `observation.json` with this shape (timestamps must be ISO 8601 with a timezone):

```json
{
  "event_id": "event_0001",
  "session_id": "session_001",
  "sequence": 1,
  "account_ref": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "probe_id": "devices.linked_inventory",
  "status": "UNKNOWN",
  "value": null,
  "uncertainty": "UNKNOWN",
  "observed_at": "2026-12-24T10:00:00+01:00",
  "captured_at": "2026-12-24T10:00:00+01:00",
  "source": "OWNER",
  "context": {"platform": "android"}
}
```

Do not enter phone numbers, passwords, QR/OTP or pairing codes, tokens or message content. `account_ref` must be a pseudonymous 32-character lowercase hex string generated outside this illustrative example; the example is fictional.

### 3. Append the observation and verify the ledger

```bash
pairguard-arch observe ./workspace_pg ./observation.json
pairguard-arch verify ./workspace_pg
pairguard-arch assess ./workspace_pg
```

The same `event_id` cannot be appended twice. Post-ingestion modifications are detected during verification.

### 4. Create an external checkpoint

From Python:

```python
from pairguard_arch_v0.ledger import create_checkpoint, verify_checkpoint

create_checkpoint("./workspace_pg", "/external/path/checkpoint.json")
print(verify_checkpoint("./workspace_pg", "/external/path/checkpoint.json"))
```

Store the checkpoint on separate, preferably offline, media. A checkpoint replaced together with the workspace does not protect against coordinated compromise.

### 5. Run the tests

```bash
pytest -q
```

## NUCLEUS-6 modules: actual v0 scope

- **TSN-Core:** 0.60/0.25/0.15 weighted score and review thresholds; not a probability.
- **Mobile Sandbox:** logical quarantine inside this program; not an OS sandbox.
- **Phase-0:** local signature and distinct-key quorum verification; no distributed consensus or networking.
- **COF:** lifecycle state machine with lease, CAS generation and reference counting.
- **ADN_emb_com Auditor:** hash/manifest/projection/weight checks; no proof of semantic quality or tensor reconstruction.
- **HLCTC:** review-action selection; no PKI revocation or automatic purge.

## Package contents

- `src/pairguard_arch_v0/`: complete Python prototype source.
- `tests/`: unit and integrity tests.
- `docs/FORMALIZATION_FR.md` and `docs/FORMALIZATION_EN.md`: bilingual formalization.
- `SOURCE_INVENTORY/`: catalog of user-supplied source names, sizes and hashes; original sources are not copied into this deliverable.
- `LICENSE.txt` and `LICENSE_FR.txt`: requested custom license.

## Scientific and security status

This is a local research prototype with no field study, independent audit, false-positive/negative measurement or enterprise PKI/HSM. TSN weights require validation on authorized data before operational use. Phase-0 trusted keys must be enrolled independently. This package is neither a surveillance service nor forensic proof.

## License and project privacy

The requested terms are recorded in `LICENSE.txt` and `LICENSE_FR.txt`: a zero-fee arrangement may be considered only while the enterprise's total revenue across all revenue streams does not exceed USD 1,000,000; **every commercial use still requires a prior written agreement signed by Bensalem Nassim**. The signed agreement must specify the enterprise perimeter and revenue measurement period. This is a custom, non-OSI license template, not legal advice; no signature by the author is represented here.

This package does not publish original source documents or the full model. The complete model is reserved for releases published by the author, at a time and place chosen by the author. No public release or external upload was performed in this work.
