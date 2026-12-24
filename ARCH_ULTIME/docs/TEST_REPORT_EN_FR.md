# Final test report / Rapport final des tests

**Verification date / Date de vérification:** 2026-12-24

## Results / Résultats

| Package | Result / Résultat | Command |
|---|---:|---|
| ARCH_ULTIME current complete graph | **57 passed** | `PYTHONPATH=src python -m pytest -q -p no:cacheprovider tests` |
| PairGuard_arch_v_0 | **18 passed** | same command from PairGuard package root |
| ARCH_ULTIME_ACCE | **20 passed** | same command from ACCE package root |

ARCH_ULTIME tests completed in 5.41 s (pytest-reported test time; process startup was longer). PairGuard tests completed in 0.33 s; ACCE tests in 3.87 s.

## Final checkpoint smoke verification / Vérification rapide du checkpoint final

- Strict state-dict loading: PASS; no missing or unexpected keys.
- Forward pass: PASS; logits shape `[1, 24, 259]`; all values finite.
- One-token deterministic generation: PASS.
- Final inference checkpoint SHA-256: `f980d580e49c852154cbceb186c893796659b6f7e6f393e9c7fb5b5fbb25bb1f`.
- Calibration source checkpoint `ARCH_ULTIME_complete_v15.pt` SHA-256: `334291698ccecf6d57f7ba87fb036c62fffab930e573790aaec14335eba95274`, identical to the hash recorded in the calibration report.

## Calibration / Calibration

Validation-only calibration covered 109 rows, 636 windows and 55,329 valid byte tokens. Raw key keep fraction target was 0.70; measured runtime fallback fraction was 0.04218402646 (4.2184%). The thresholds are empirical control settings, not calibrated probabilities.

## Not verified / Non vérifié

The full held-out evaluation of the exact final 1,000-update checkpoint did not complete in the available execution window. No final checkpoint test CE, full validation/test score, final latency, generation throughput or comparison against Transformer is claimed. The historical `completed_full_evaluation_final.json` evaluates checkpoint v3 and is explicitly not the final checkpoint result.

These tests do not certify production security, hardware acceleration, theoretical identity to every statement in the original theory documents, general language quality, or out-of-distribution performance.
