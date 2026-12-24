# Data policy / Politique des données

The raw ARCH-derived training corpus is not redistributed. The selected ACCE adaptation was trained using externally supplied `train.jsonl` and `validation.jsonl` data whose SHA-256 values are stored in `artifacts/checkpoints/acce_training_report.json`. The source-derived corpus rows and texts are excluded. To retrain, provide your own authorized JSONL corpus via `--data-root`.

Le corpus brut dérivé d'ARCH n'est pas redistribué. L'adaptation ACCE sélectionnée a été entraînée sur des fichiers `train.jsonl` et `validation.jsonl` fournis séparément ; leurs SHA-256 sont consignés dans `artifacts/checkpoints/acce_training_report.json`. Les textes et segments de corpus dérivés des sources sont exclus. Pour réentraîner, fournissez votre propre corpus JSONL autorisé via `--data-root`.
