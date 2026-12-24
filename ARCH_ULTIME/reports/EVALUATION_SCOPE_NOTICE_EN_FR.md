# Evaluation scope notice / Avis sur la portée des évaluations

`reports/completed_full_evaluation_final.json` and `reports/completed_full_evaluation.json` are historical reports produced for earlier checkpoint lineage (`ARCH_ULTIME_complete_v3` / earlier architecture state). They are retained for reproducibility and diagnostics only.

They are **not** measurements of the current final inference checkpoint `ARCH_ULTIME_complete_final_inference.pt` (selected update 1,000 after the final HME warm-start fine-tuning). The final full evaluation command was attempted at batch sizes 8, 32 and 64 but exceeded the available execution window before output was written. The final held-out test CE, final forward latency, final generation latency and final Transformer comparison therefore remain unreported.

The final calibration report is valid for its declared source checkpoint `ARCH_ULTIME_complete_v15.pt`; SHA-256 was independently checked and matched. The final inference checkpoint was independently loaded strictly and smoke-tested (finite forward logits and one-token generation).
