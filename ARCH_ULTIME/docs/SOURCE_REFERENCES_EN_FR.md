# Source references / Références des sources

This register records the names and subject matter of the user-supplied materials. It intentionally does **not** reproduce their original contents. The original files remain in the private working area and are not included in the release archives.

Ce registre conserve les noms et le sujet des documents fournis par l'utilisateur. Il ne reproduit **pas** leur contenu original. Les fichiers originaux restent dans l'espace de travail privé et ne sont pas inclus dans les archives livrées.

## A. Main ARCH / PairGuard archive

**Archive:** `ARCH_ULTIME_PairGuard.rar`

- `ARCH_ULTIME_PERMANENT/` — prior ARCH_ULTIME implementation, checkpoints, training/evaluation scripts, reports, architecture/limits documentation, work registry snapshots and recovery instructions. The release contains a curated code/checkpoint subset plus newly written audit documentation; it does not include the user's original theory source files or their raw training text.
- `Arch_theories/Livraison_ARCH_Bensalem_Nassim.zip` — ARCH theory and correction bundle. Relevant named documents include:
  - `ARCH_ultimate_model_EN.md` — consolidated ARCH_ULTIME model specification and mechanisms.
  - `ARCH_modele_ultime_FR.md` — French model description.
  - `Arch_1_0.tex`, `Arch_2_0.tex` — original ARCH 1.0 and ARCH 2.0 theory sources.
  - `Arch_1_0_corrige_FR.tex`, `Arch_2_0_corrige_FR.tex` — corrected TeX versions.
  - `Arch_1_0_EN.md`, `Arch_2_0_EN.md`, corrected English/French Markdown documents — explanatory and corrected specifications.
  - `all_hl_modifier_EN.md`, `all_hl_modifier_corrige_FR.md` — HLCTC-related proposal/correction material.
  - `GLOBAL_AUDIT_EN.md`, `AUDIT_GLOBAL_FR.md`, correction registers and SHA-256 manifest — source audit and correction history.
- `theories/theories/` — research/theory family including:
  - `DDD_Base_theorie_des_empreintes_complete_order_5.tex` — fingerprint/complete-order theory.
  - `EX12_FINAL_SCIENTIFIC_REPORT.tex`, `rapport_analyse_ex3_ex10.tex` — experiment and analysis reports.
  - `arch_up_formalisme_0.tex` — ARCH formalism.
  - `eGenBrain_1.tex`, `th_brain_gen_0.tex`, `th_eGenBrain_0.tex`, `th_gen_0.tex` — eGenBrain/brain-generation theory family.
  - `formalime_model_eLLM_v0.tex`, `formalise_model_eLLM_v1.tex`, `formalisme_eGenBrain_v1.tex` — eLLM/eGenBrain formalization family.
  - `source_th_emp_llm_0.tex`, `source_th_emp_llm_v02.tex` — empirical LLM theory.
  - `th_sondes_core_0.tex`, `th_sondes_core_1.tex`, `th_sondes_core_test_0.tex`, `th_sondes_core_test_1.tex` — probe/core theory and test variants.
  - `theorie_programation_compositionnelle_2.tex`, `_3.tex`, `_NG_0.tex` — compositional programming theory.
  - `observation_formalisme_full_0_bundle.zip`, `pack_complet_PC_NG.zip`, `travail_quantique_empreintes_1_livrables.zip`, `travail_quantique_empreintes_resultat.zip` — nested theory/result bundles. Their contents are inventoried and hashed in the private working manifest, not copied into this release.
- `PairGuard_GhostPairing_Defense_2.0.1_ResearchOnly.zip` — prior PairGuard model, documentation, contracts, evidence handling and tests. It is not copied into the PairGuard_arch_v_0 deliverable; the new implementation is a separately developed package.
- `ARCH_ULTIME_PERMANENT/sources/ARCH_1_0_ACCE_RELEASE.zip` — prior ARCH 1.0 ACCE release, including five-view model components, ACCE variants, training/evaluation code, checkpoints and reports. The present `ARCH_ULTIME_ACCE` package is an explicitly labeled four-view adaptation and is not a byte-identical port.
- `ARCH_ULTIME_PERMANENT/sources/theorie_anc.rar` — earlier/theory archive referenced by the supplied project.

## B. Backup archive

**Archive:** `arch_ultime_backup.rar`

The backup lists five nested packages:
1. `01_source_and_plan.tar.gz` — source and project plan.
2. `02_code_and_tests.tar.gz` — code and tests.
3. `03_trained_checkpoints.tar.gz` — trained checkpoints.
4. `04_evaluation_and_prompts.tar.gz` — evaluation results and prompt artefacts.
5. `05_release_candidate.tar.gz` — release-candidate package.

The first four extracted packages were verified in the prior audit. The fifth package was truncated in the first extraction attempt. The complete RAR container was later recovered byte-for-byte from the initial verified workspace snapshot; see `INCIDENT_REPORT_BACKUP_ARCHIVE_FR_EN.md`. The restored RAR container has the declared 5-entry index, but the current execution environment has no installed RAR5 decompressor to extract and verify the fifth compressed payload again. The original source archive and both copies are preserved.

## C. PairGuard theory set

The PairGuard source bundle and the general `theories/` collection include material on:
- typed human observations and explicit epistemic states (observed, partial, unknown, unavailable, error, skipped, redacted);
- multi-facet fingerprints, identifiability and observational equivalence;
- probe selection and distinguishability;
- trajectories, provenance and evidence integrity;
- TSN-Core, HLCTC, Mobile Sandbox, Phase-0, COF and ADN_emb_com/NUCLEUS-6 concepts.

These are topic summaries only, not a replacement for the original papers or their definitions. The formalization shipped in PairGuard_arch_v_0 states exactly which contracts are implemented and which remain research-level.

## D. Provenance and integrity

`PairGuard_arch_v_0/SOURCE_INVENTORY/all_extracted_files_sha256.csv` and `.json` record the extracted-source inventory and file hashes. The project registry and three backup manifests record the private workspace paths and snapshot checksums. No public upload or publication was performed by this packaging step.
