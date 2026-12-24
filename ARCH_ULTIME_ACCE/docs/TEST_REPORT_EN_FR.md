# Verification report / Rapport de vérification — ARCH_ULTIME_ACCE

**Date / Date:** 24 December 2026

## English

- Unit/integration suite: **20 passed** (`pytest -q`, run from the release directory with `PYTHONPATH=src`).
- Strict loading of the ACCE-C-EMB checkpoint: passed.
- ACCE forward/backward smoke test: passed with finite outputs and gradients.
- Local inference/orchestration smoke test: exit code 0; local NUCLEUS audit hash returned.
- ACCE training helper: one-update synthetic-data smoke run created a checkpoint and report; no NaN/Inf was observed.
- The reference ACCE experiment was trained for **120 updates**, batch size **2**, sequence length **96**, with **48,286 trainable parameters** and 100 transferred tensors.
- All JSON metadata/configuration files parsed successfully after final correction.

**Limitations:** the implementation is a four-view ACCE-C adaptation, not the original five-view ARCH 1.0 ACCE. The matched evaluation shows worse test byte-level cross-entropy and 48.4% higher median forward latency than ARCH_ULTIME baseline. No human-rated generation-quality or external OOD evaluation was performed. ACCE is not enabled by default.

## Français

- Suite de tests unitaires/intégration : **20 réussis** (`pytest -q`, depuis le répertoire du livrable avec `PYTHONPATH=src`).
- Chargement strict du checkpoint ACCE-C-EMB : réussi.
- Smoke test forward/backward ACCE : réussi avec sorties et gradients finis.
- Smoke test d'inférence/orchestration locale : code de sortie 0 ; hash d'audit NUCLEUS local retourné.
- Script d'entraînement ACCE : un smoke test d'une mise à jour sur données synthétiques a créé un checkpoint et un rapport ; aucune valeur NaN/Inf observée.
- L'expérience ACCE de référence a été entraînée sur **120 mises à jour**, batch **2**, séquence **96**, avec **48 286 paramètres entraînables** et 100 tenseurs transférés.
- Tous les fichiers JSON de métadonnées/configuration ont été analysés correctement après correction finale.

**Limites :** l'implémentation est une adaptation ACCE-C à quatre vues, et non l'ACCE original à cinq vues d'ARCH 1.0. L'évaluation appariée montre une CE test par octet moins bonne et une latence médiane forward supérieure de 48,4 % à la baseline ARCH_ULTIME. Aucune évaluation humaine de génération ou OOD externe n'a été réalisée. ACCE n'est pas activé par défaut.
