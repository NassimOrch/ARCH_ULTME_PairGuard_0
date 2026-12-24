# ARCH_ULTIME_ACCE — adaptation expérimentale ACCE-C-EMB

**Version du paquet :** 0.1.0-research  
**Statut :** branche expérimentale optionnelle ; modèle non activé par défaut.  
**Parent :** reconstruction de recherche ARCH_ULTIME à quatre vues.  
**Auteur désigné par le propriétaire du projet :** Bensalem Nassim.

## Contenu du paquet

Ce paquet ajoute un chemin d'attention expérimental de type ACCE-C au modèle ARCH_ULTIME à quatre vues. La variante sélectionnée utilise la vue EMB comme base et trois branches de correction causales de faible rang provenant des vues CHAR, ST et HME restantes. Le tokenizer à quatre vues et le vocabulaire octet sont conservés.

Il ne s'agit **pas** d'une intégration octet par octet du modèle ACCE à cinq vues présent dans la livraison ARCH 1.0 fournie. En particulier, ARCH_ULTIME ne possède pas de vue META indépendante ; l'architecture ACCE originale à cinq vues ne peut donc pas être déclarée entièrement portée. L'adaptateur est explicitement nommé ACCE-C-EMB.

## Évaluation appariée (rapport de référence à 200 répétitions)

Protocole : mêmes partitions de validation (109 lignes) et de test (126 lignes), entropie croisée au niveau octet UTF-8, contexte 96, batch 1, CPU, un thread PyTorch, 5 échauffements et 200 mesures de latence forward.

| Modèle | CE test / octet | Latence médiane forward |
|---|---:|---:|
| ARCH_ULTIME baseline (SFT v1) | 2,398944 | 7,9995 ms |
| ARCH_ULTIME + ACCE-C-EMB | 2,414107 | 11,8724 ms |
| Transformer compact (SFT v1) | 2,758832 | 0,5122 ms |

ACCE-C-EMB est moins bon que sa baseline ARCH sur la CE test d'environ 0,63 % et 48,4 % plus lent en latence médiane forward. Le Transformer est nettement plus rapide avec ce protocole CPU, mais sa CE test par octet est plus élevée. Les mesures excluent la tokenisation et la boucle de génération autorégressive ; elles ne constituent pas une évaluation humaine de la qualité.

**Décision :** ne pas activer ACCE-C-EMB par défaut. Le conserver comme branche de recherche reproductible pour les ablations et un entraînement ultérieur.

## Aperçu de l'implémentation

- Le modèle conserve quatre vues CHAR/ST/EMB/HME.
- ACCE utilise 4 têtes d'attention (dimension de tête 12), des branches de correction linéaire causale de rang 8 et des projections Q/K/V/sortie avec LoRA.
- EMB est la vue de base par défaut. Le chemin de base utilise une attention dense avec masque causal.
- Les trois vues non principales fournissent des champs de correction linéaires préfixes. HLCTC ajuste le budget de correction selon le niveau de confiance : complet au niveau 0, moitié au niveau 1, désactivé au niveau 2.
- La dissimilarité Corde/Super-Cord influence les scores de l'attention de base.
- CRC reste une agrégation de préfixe causale.
- Le scalaire d'incertitude est calculé par les branches de correction, mais n'est actuellement pas utilisé comme signal de décision en aval ; il ne faut pas le présenter comme un fallback complet gouverné par l'incertitude.
- Le chemin ACCE est temporellement dense pour l'attention de base et calcule une dissimilarité Cord paire ; aucun gain de complexité sublinéaire n'est revendiqué.

## Installation et exécution

Python 3.10+ et PyTorch sont requis :

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install pytest
```

Lancer un prompt local :

```bash
python scripts/run_acce_inference.py \
  --prompt "Describe the causal ACCE branch." \
  --checkpoint ARCH_ULTIME_ACCE_C_EMB_120steps_seq96.pt \
  --max-new-tokens 120
```

Le checkpoint sélectionné par défaut est :

`artifacts/checkpoints/ARCH_ULTIME_ACCE_C_EMB_120steps_seq96.pt`

La sortie peut être incohérente ; le projet ARCH parent n'a pas satisfait le critère de qualité conversationnelle.

## Tests

```bash
PYTHONPATH=src python -m pytest -q tests
```

Les tests incluent la suite unitaire ARCH parent ainsi que des contrôles forward/backward ACCE et le chargement strict du checkpoint. Des tests réussis ne démontrent ni la qualité linguistique ni un gain de performance.

## Réentraînement ACCE sur un corpus autorisé

Le corpus brut dérivé du projet est volontairement exclu. Fournissez des fichiers externes `train.jsonl` et `validation.jsonl`, avec une ligne `{"text": "..."}` par enregistrement :

```bash
python scripts/train_acce.py \
  --data-root /chemin/absolu/vers/jeu_autorise \
  --init-checkpoint artifacts/checkpoints/ARCH_ULTIME_baseline_sft_v1_replay.pt \
  --steps 120 \
  --batch-size 2 \
  --seq-len 96 \
  --out artifacts/checkpoints/mon_experiment_acce.pt
```

Cette commande adapte uniquement les paramètres d'attention ACCE tout en transférant les poids du modèle parent dont les formes sont compatibles. Elle ne recrée pas le modèle original ARCH 1.0 à cinq vues.

## Sources, confidentialité et Releases

Les documents théoriques originaux ARCH 1.0/2.0 et le corpus dérivé ne sont pas inclus. `docs/SOURCE_REFERENCES_EN_FR.md` nomme les sources et résume leurs thèmes. Le modèle complet à l'échelle de production et tout futur paquet officiel complet ne seront publiés que dans les **Releases** officielles de l'auteur, lorsque celui-ci décidera de les rendre publics. Ne faites pas de miroir et ne redistribuez pas ce paquet privé de recherche.

## Licence

Voir `LICENSE.txt` et `LICENSE_FR.txt`. Tout usage commercial exige un accord écrit préalable signé par Bensalem Nassim. Un accord sans redevance peut être envisagé uniquement tant que les revenus agrégés de l'entreprise, toutes sources confondues, ne dépassent pas 1 000 000 USD. Le téléchargement ne confère aucun droit commercial.

## Reproduire l'évaluation appariée

Préparez un répertoire privé contenant `validation.jsonl` et `test.jsonl`, avec un objet JSON par ligne et un champ `text` UTF-8. Utilisez exactement les mêmes partitions pour les trois modèles. Le corpus brut dérivé des sources originales n'est volontairement pas distribué.

```bash
python scripts/evaluate_models.py \
  --data-root /chemin/absolu/vers/corpus_prive \
  --seq-len 96 \
  --latency-repeats 200 \
  --out reports/matched_evaluation.json
```

Les checkpoints par défaut sont la baseline ARCH_ULTIME SFT v1, l'expérience ACCE-C-EMB de 120 mises à jour avec séquence 96 et la baseline Transformer SFT v1. Le rapport mesure la CE du prochain octet et la latence forward seule ; il n'évalue pas humainement les réponses générées et ne mesure pas la génération de bout en bout.
