# Final release verification / Vérification finale de livraison

**Date:** 2026-12-24  
**Project:** ARCH_ULTIME / PairGuard_arch_v_0 / ARCH_ULTIME_ACCE  
**Delivery mode:** private handoff only; no public publication.

## Packages
- `ARCH_ULTIME.zip`: latest complete-graph source, final training and inference checkpoints, calibrated config, bilingual docs and tests.
- `PairGuard_arch_v_0.zip`: separate PairGuard project.
- `ARCH_ULTIME_ACCE.zip`: separate ACCE research branch.
- `AU_PRIVATE_DELIVERABLES.zip`: all three projects and shared bilingual source/audit documents.

Each ZIP is under 200 MiB. CRC validation and clean extraction validation are recorded in the final archive manifest. SHA-256 checksums are published alongside the archives. The combined ZIP contains the same three project directories; standalone archives are supplied independently.

## Final verified tests
- ARCH_ULTIME: 57 passed.
- PairGuard_arch_v_0: 18 passed.
- ARCH_ULTIME_ACCE: 20 passed.
- Final ARCH inference checkpoint strict load: PASS.
- Final ARCH forward finite-output smoke test: PASS.
- Final ARCH deterministic one-token generation smoke test: PASS.
- Validation-only runtime calibration: PASS; 4.2184% measured fallback.
- Calibration-source checkpoint hash match: PASS.

## Important stopping point
The final full held-out evaluation of the current 1,000-update checkpoint did not complete. Historical evaluation files refer to v3 and are not valid results for the current final checkpoint. The release status docs state exactly what remains.

## Privacy and contents
The source archives, original theory documents and raw text-derived JSONL corpus are not present in release ZIPs. Bilingual source registers/manifests identify source names, content scope and hashes instead. Checkpoints are trained weights and are included.

## License
The custom terms are in both LICENSE files in each package: free/no-fee permission may be considered only while aggregate enterprise revenue across all revenue streams does not exceed USD 1,000,000; any commercial use requires a prior written agreement signed by Bensalem Nassim. No public release or external upload was performed.
