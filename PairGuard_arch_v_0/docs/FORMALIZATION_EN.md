# PairGuard_arch_v_0 — technical formalization and security contract

**Version:** 0.1.0 — **Status:** local research prototype, not certified  
**Project author stated in the request:** Bensalem Nassim

## 1. Purpose and system boundaries

PairGuard_arch_v_0 combines typed manual observations from PairGuard 2.0 with a six-module NUCLEUS-6 security orchestration inspired by the supplied ARCH documents. It does not connect to WhatsApp, Meta, networks, phones or accounts. It does not read messages, decode QR codes, collect OTPs, access contacts or perform account/device administration. Probes are user-visible questions answered manually by an owner or authorized witness.

The system returns a review level, never a security certification. `NO_ANOMALY_OBSERVED` means only that no positive signal was recorded in the supplied observations; it does not prove an account or device is safe.

## 2. Formal domain and events

Let:
- \(P\) be the finite set of declared probes;
- \(C\) be the set of observation contexts (platform, version, locale, capture method);
- \(Y_p\) be the typed value set for probe \(p\);
- \(S=\{OBSERVED, PARTIAL, UNKNOWN, UNAVAILABLE, ERROR, SKIPPED, REDACTED\}\);
- \(E\) be the set of validated events.

An event is:

\[
e=(id,sid,n,a,p,s,y,u,t_o,t_c,r,c)
\]

where `id` is the event identifier, `sid` the session, \(n\) the sequence number, \(a\) a pseudonymous account reference, \(p\in P\) a probe, \(s\in S\) its epistemic status, \(y\in Y_p\cup\{\bot\}\) its value, \(u\) the uncertainty label, \(t_o\) observation time, \(t_c\) capture time, \(r\) declared provenance and \(c\in C\) context.

**Epistemic contract:** only `OBSERVED` with `NONE_REPORTED` directly constrains the hypothesis set. For every other status, \(y=\bot\). Missing data is never converted into a negative observation. Events from different contexts or sessions are never merged.

Sensitive or unnecessary fields are not accepted by the schema. Account identifiers are local pseudonyms. No direct account identifier, phone number, token, QR or OTP belongs in the evidence record.

## 3. Multi-facet fingerprint and quotient

Each probe has a facet \(f(p)\) and scale \(\ell(p)\). A session fingerprint is:

\[
I^{c}_{G}(x)=\left(I_{inv},I_{int},I_{acc},I_{ctx},I_{prov}\right).
\]

The facets are inventory, interaction, account, context and provenance. Every item retains its epistemic status and scale. A fingerprint is comparable only under matching context and compatible protocol/schema versions.

For an observation map \(\Phi^c_P:X\to Y\):

\[
x\sim^c_P x' \iff \Phi^c_P(x)=\Phi^c_P(x').
\]

Equality is exact within the observed protocol; it does not assert identity of the real underlying states. The fingerprint defines an empirical partition of observable states, not a reconstruction of the account or device.

A property \(q:X\to Z\) is identifiable through \(\Phi\) if and only if it is constant on each fibre:

\[
\forall x,x',\;\Phi(x)=\Phi(x')\Rightarrow q(x)=q(x').
\]

Otherwise the system must report `NON_IDENTIFIABLE`/`INCONCLUSIVE`; it must not select a hypothesis arbitrarily.

## 4. Hypotheses and minimax probe selection

Let \(H\) be a finite set of 1 to 128 explicit hypotheses. A certain observation removes only hypotheses that contradict it. No probabilistic prior is introduced.

For an allowed probe \(p\) with strictly positive cost \(c_p\), define:

\[
W(p)=\max_y|\{h\in H:h(p)=y\}|,\qquad
G(p)=\frac{|H|-W(p)}{c_p}.
\]

The compiler selects \(\arg\max_p G(p)\), breaking ties deterministically in lexicographic order. It never runs the probe: it proposes a manual observation to be performed separately by an authorized human. If no probe separates the remaining hypotheses, it returns `NO_SEPARATING_PROBE`.

## 5. Trajectory and time

Sequence numbers and observed/capture timestamps are retained separately. Sequence gaps, capture delays and temporal regressions are data-quality anomalies; they are not repaired by interpolation. Causality is not inferred from a mere ordering.

Current state (latest observation per probe) and full trajectory are distinct objects. A state fingerprint cannot substitute for a trajectory fingerprint.

## 6. Evidence integrity: ledger and signatures

Each record is canonicalized as deterministic JSON, chained to the previous hash and signed with Ed25519:

\[
h_i=SHA256(CJSON(b_i)),\quad
\sigma_i=Ed25519.Sign(sk,h_i).
\]

The body includes sequence number, event identifier, creation time, type, payload, previous hash and key identifier. Writes are locked, append-only at the application layer and followed by `fsync`. Replayed identifiers, broken sequences, invalid hashes and invalid signatures cause verification failure.

A signed checkpoint can be kept outside the workspace. Verification compares the exact ledger prefix hash with the checkpoint to detect truncation or forks before that checkpoint. A checkpoint kept on the same disk and under the same control is not protection against coordinated compromise.

**Signature scope:** it attests post-ingestion integrity and use of the configured local key. It does not prove that an observation is true, identify its real-world author, or attest hardware. Real deployment requires independent public-key distribution, external secret management, isolated backup media and cryptographic review.

## 7. NUCLEUS-6: six modules and pipeline

Target flow:

`Observation → TSN-Core → Ghost/log → Mobile Sandbox → Phase-0 → ADN_emb_com Auditor → HLCTC Immunity Policy → COF`

### 7.1 TSN-Core

It consumes normalized signals \(S_L,S_C,S_H\in[0,1]\) and computes:

\[
S=0.60S_L+0.25S_C+0.15S_H.
\]

This is a policy index, **not a calibrated probability**. The implementation uses non-overlapping intervals: LOW \([0,.25)\), MED \([.25,.50)\), HIGH \([.50,.75)\), CRIT \([.75,1]\). The thresholds follow the ARCH documents; half-open intervals resolve their overlapping shared endpoints.

### 7.2 Mobile Sandbox

v0 provides **logical quarantine inside the application**, recording reason, time and expiry. It does not isolate an OS process, phone, account or network. Release requires explicit authorization from the HLCTC controller.

### 7.3 Phase-0

The verifier validates Ed25519 PoO packets from distinct approved key identifiers, packet age, common subject and common source hash. Quorum size is configurable. In this version the verifier is local: it runs no network replication or distributed consensus. A quorum is meaningful only if trusted keys are enrolled independently and their holders are truly independent.

### 7.4 COF

Lifecycle:

`ABSENT → EPHEMERAL → SEMI-ACTIVE → ACTIVE → ARCHIVED → ABSENT`.

- `EPHEMERAL → SEMI-ACTIVE`: use count \(N_{use}\ge5\).
- `SEMI-ACTIVE → ACTIVE`: \(L_{rec}<0.12\) and risk score below MED (\(S<0.50\)).
- `ACTIVE → ARCHIVED`: no use for at least 7 days and `refcount=0`.
- `ARCHIVED → ABSENT`: current use count is zero and more than 30 days have passed since archiving, with `refcount=0`.

Each critical transition requires a named lease, expected generation (compare-and-swap) and consistent references. A positive reference count prevents premature archive/deletion. `N_use` is reset at archiving because it denotes current usage, not lifetime count.

### 7.5 ADN_emb_com Auditor

v0 validates a canonical manifest hash, projection identifier and finite nonnegative weights summing to one. It does not certify embedding reconstruction or semantic quality; actual tensor identity, reconstruction error and version metadata must be added before production cache/weight use.

### 7.6 HLCTC Immunity Policy

LOW: Ghost logging. MED: logical quarantine. HIGH: Phase-0 verification. CRIT: human review and preventive quarantine. If required quorum is invalid, action is `HOLD_FOR_REVIEW`. No blocklist, PKI revocation, data purge or external action is automatic in v0. Those operations need a separate authorized and audited procedure.

## 8. Non-action and safety contract

The code makes no external calls and does not execute probes. All inputs are declarative. Permitted effects are validation, local computation, signed logging and internal logical quarantine. Forbidden actions include account login, message/contact access, OTP/QR/token reading, device control, sending messages or writing to a third-party account.

## 9. Validation matrix and limitations

- Included tests cover event schema, preservation of UNKNOWN, context separation, non-executing minimax, non-identifiability, Ed25519 chain, replay protection, truncation using an external checkpoint, quorum, COF lease/CAS/refcount and logical quarantine.
- Limitations: local prototype; no WhatsApp field study; TSN weights not empirically validated; no independent red-team review; no enterprise PKI/HSM; no OS sandbox; no distributed consensus; no false-positive/negative measurements.
- Unit tests do not prove real-world security or validate every theoretical hypothesis.

## 10. Source traceability

Primary working references:
- PairGuard 2.0.1: `README_EN.md`, `docs/FORMAL_MODEL_V2_FR_EN.md`, `docs/ARCHITECTURE_V2_FR_EN.md`, `docs/DATA_CONTRACT_V2.md`, `docs/SECURITY_AND_ASSURANCE_FR_EN.md`, `docs/THREAT_MODEL_V2.md`, `docs/THEORY_TRACEABILITY_FR_EN.md`, `docs/OPEN_ISSUES_FR_EN.md`.
- Theories: `DDD_Base_theorie_des_empreintes_complete_order_5.tex`, `NGeGenBrain_observation_formalisme_full_0.tex` and `observation_formalisme_full_0_bundle.zip`, `th_sondes_core_1.tex`, `theorie_programation_compositionnelle_3.tex`, `theorie_programation_compositionnelle_NG_0.tex`, `eGenBrain_1.tex`, `EX12_FINAL_SCIENTIFIC_REPORT.tex`, the PCH document family and experimental reports. A complete source-name, size, extracted-title and SHA-256 catalog is in `SOURCE_INVENTORY`.
- ARCH: `ARCH_ultimate_model_EN.md`, `Arch_1_0.tex`, `Arch_2_0.tex`, corrected versions and NUCLEUS-6 sections. ARCH generation remains separate; v0 does not embed the ARCH language model.

This formalization does not claim that all theory documents are proven. It retains mechanisms that can be specified and implemented locally; experimental, quantum and neural extensions are not part of the decision path.
