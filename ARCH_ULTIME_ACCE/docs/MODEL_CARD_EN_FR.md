# Model card / Fiche du modèle — ARCH_ULTIME_ACCE

## English
This is an experimental four-view ACCE-C-EMB adaptation. It has 134,393 total parameters and was trained for 120 updates on ACCE attention parameters only (48,286 trainable parameters), batch size 2, context 96. It is not the original five-view ARCH 1.0 ACCE model. It did not improve the matched ARCH baseline: test CE/byte 2.414107 vs 2.398944; median forward latency 11.8724 ms vs 7.9995 ms (+48.4%). No human-rated quality or external OOD evaluation was run. Research only.

## Français
Il s'agit d'une adaptation expérimentale ACCE-C-EMB à quatre vues. Elle compte 134 393 paramètres au total et a été entraînée pendant 120 mises à jour uniquement sur les paramètres d'attention ACCE (48 286 paramètres entraînables), batch 2, contexte 96. Ce n'est pas le modèle ACCE ARCH 1.0 original à cinq vues. Elle n'a pas amélioré la baseline ARCH appariée : CE test/octet 2,414107 contre 2,398944 ; latence médiane forward 11,8724 ms contre 7,9995 ms (+48,4 %). Aucune évaluation humaine de qualité ni évaluation OOD externe n'a été réalisée. Recherche uniquement.
