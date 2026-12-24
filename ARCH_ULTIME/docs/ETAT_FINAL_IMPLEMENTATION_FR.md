# ARCH_ULTIME — état final de l'implémentation et de la livraison

**Version livrée :** `ARCH_ULTIME_COMPLETE_RESEARCH_V1`  
**Checkpoint sélectionné :** mise à jour globale 1 000 (fine-tuning avec reprise après ajout des composants HME)  
**Statut :** code, checkpoint, calibration sur validation, tests et intégrité du paquet vérifiés. Le benchmark final sur le jeu de test pour ce checkpoint précis **n'est pas terminé**.  
**Désignation de l'auteur/titulaire fournie par le propriétaire du projet :** Bensalem Nassim.

## 1. Mécanismes implémentés et chemin d'exécution

| Mécanisme | Implémentation dans ce paquet | Preuve / limite |
|---|---|---|
| Dynamic Key Gating | Gate sigmoïde appris, évalué par position, appliqué avant la projection K/V ou l'utilisation des clés candidates. Seuils calibrés uniquement sur validation. | `src/arch_ultime/attention.py`, `adaptive.py`; `reports/router_calibration_final.json`; tests `test_full_mechanisms.py`. La calibration mesure environ 70 % de clés conservées par couche. |
| HLCTC_s / Subspace Pruning | Sélection de groupes de caractéristiques actifs ; le chemin attention/représentation est restreint à ces dimensions. La purge est appliquée au `forward` complet et au chemin incrémental. | `adaptive.py`, `attention.py`; tests de régression couvrant le `forward`, l'inférence incrémentale et la purge. La configuration testée active 50 % des dimensions. |
| Beam-Gating dynamique TSN-Core | Le risque/la criticité à l'exécution contrôle la largeur du beam et le choix de route ; le repli de sécurité demeure disponible lorsque les alarmes ou l'ambiguïté l'exigent. | `adaptive.py`, `attention.py`; métriques de beam/repli par couche et calibration sur validation. |
| Attention multi-chemins | Quatre chemins sont représentés et combinés : local, partagé, préfixe et décroissance. Leurs poids contribuent à la sortie d'attention. | `attention.py`; tests et métriques d'exécution par chemin. |
| K/V partagé et cache incrémental | Les projections K/V partagées sont préparées avant la boucle des couches ; un état KV par couche est conservé pour la génération incrémentale, borné par le contexte et recalé lors du dépassement de contexte. | `model.py`, `cache.py`, `attention.py`; tests d'équivalence complet/incrémental et de dépassement/recalage. Il s'agit d'un cache logiciel, pas d'un cache distribué ou inter-processus. |
| Supervision NUCLEUS-6 | Six rôles logiciels sont appelés : TSN-Core, Mobile Sandbox, Phase-0, COF, auditeur ADN_emb_com et politique immunitaire/HLCTC. Le paquet inclut observations et politiques signées, vérification Ed25519, séquençage/nonce anti-rejeu, intégrité par chaîne de hash, état du cycle COF, rotation des clés et tests de persistance. | `nucleus_security.py`, `adaptive.py`; `test_nucleus_security.py`; suite complète. Il s'agit d'un plan de contrôle logiciel local, pas d'une frontière de sécurité de production certifiée indépendamment, d'un HSM, d'un environnement d'exécution de confiance ou d'une sandbox OS. |
| HME / SHMEF | Groupes hiérarchiques d'experts/dimensions et sélection par token pour restreindre les blocs actifs ; interactions d'opérateurs : produit scalaire, corrélation, AND/OR sémantiques, projection dimensionnelle et mise à jour contextuelle sur les dimensions DperD actives. | `hme.py`; `test_full_mechanisms.py`; métriques d'exécution. |
| PQ / HNSW | Représentations/codes de quantification produit générés ; un graphe de proximité hiérarchique en mémoire sélectionne des candidats, rerankés dans cet ensemble, avec repli exhaustif contrôlé. | `pq.py`, `hme.py`; tests de navigation, shortlist et repli. L'index livré est un petit index de recherche, pas une base vectorielle de production. |
| VPU | Un planificateur logiciel de ressources sélectionne des budgets bornés de clés actives, chemins et threads selon les contraintes d'exécution. | `vpu.py`; tests de budget/charge et diagnostics. Ce n'est **pas** un accélérateur VPU physique ni une implémentation de kernels matériels. |
| Supervision runtime NUCLEUS/ADN | Les alarmes couvrent l'intégrité/dérive K/V, les anomalies d'activation, la cohérence des sous-espaces, les anomalies de beam et le budget mémoire. Les causes d'alarme/repli sont exposées dans les métriques. | `nucleus_security.py`, `attention.py`; tests unitaires et d'intégration. |

Il s'agit d'implémentations logicielles de recherche exécutables des mécanismes nommés, et non d'une affirmation que chaque équation, paramètre, hypothèse matérielle ou variante implicite de tous les documents théoriques a été prouvée identique. Les documents de traçabilité source-code précisent les correspondances effectivement réalisées.

## 2. Entraînement et checkpoint sélectionné

- Architecture : graphe actuel complet avec gating dynamique, pruning de sous-espaces, contrôle TSN du beam, attention à quatre chemins, cache KV partagé/par couche, six rôles NUCLEUS, HME/SHMEF, PQ/HNSW et planification logicielle VPU.
- Méthode : **fine-tuning avec reprise (warm-start)**, et non pré-entraînement depuis une initialisation aléatoire.
- Origine du warm-start : `ARCH_ULTIME_complete_v3.pt` ; les paramètres HME ajoutés après ce checkpoint ont été initialisés/entraînés dans la passe suivante.
- Mises à jour cumulées inscrites dans le rapport final : **1 000**.
- Batch : 4 ; contexte : 96 octets ; CPU ; une seule graine `20261224`.
- Meilleure cross-entropy octet du sous-ensemble de validation : **2,293501214834111** à l'étape 1 000 (sous-ensemble de 16 lignes, 7 073 tokens valides). C'est une métrique de sélection d'entraînement, pas le score de validation complet.
- Checkpoint d'inférence : `artifacts/checkpoints/ARCH_ULTIME_complete_final_inference.pt`.
- État complet de l'entraînement/optimiseur : `artifacts/checkpoints/ARCH_ULTIME_complete_final_training.pt`.
- Le rapport de calibration cible `ARCH_ULTIME_complete_v15.pt` ; son SHA-256 a été comparé au fichier et correspond exactement.
- Calibration sur validation seulement : 109 lignes, 636 fenêtres, 55 329 tokens valides ; conservation brute ciblée de 0,70 des clés ; repli mesuré **0,042184** (4,2184 %), sous le plafond configuré de 10 %. Le rapport précise que ces seuils sont des contrôles empiriques runtime et non des probabilités calibrées.

## 3. Vérifications terminées pour cette remise

- Tests ARCH_ULTIME : **57 réussis**.
- Tests PairGuard_arch_v_0 : **18 réussis**.
- Tests ARCH_ULTIME_ACCE : **20 réussis**.
- Checkpoint d'inférence final : chargement strict du `state_dict` sans paramètre manquant/inattendu ; un `forward` a produit des logits finis de forme `[1, 24, 259]` ; génération d'un token réussie.
- Le SHA-256 de `router_calibration_final.json` correspond à celui de `ARCH_ULTIME_complete_v15.pt`.
- Les archives de livraison sont reconstruites à partir de l'arborescence finale, testées CRC ZIP, extraites dans un dossier vierge et vérifiées en SHA-256.

## 4. Point d'arrêt exact — tâche non terminée

La tâche suivante a été tentée mais **n'a pas abouti** :

**Évaluation complète held-out du checkpoint final à 1 000 mises à jour**, avec `scripts/evaluate_complete.py` sur l'intégralité des splits validation et test, plus latence `forward` et génération. Plusieurs essais avec batchs 8, 32 et 64 ont dépassé la fenêtre d'exécution interactive avant l'écriture de `completed_full_evaluation_final_v2.json`. En conséquence :

1. Aucun score de cross-entropy test du checkpoint final n'est revendiqué.
2. Aucune latence ni capacité de génération du checkpoint final n'est revendiquée.
3. Aucune comparaison du checkpoint final avec le Transformer n'est revendiquée.
4. Le fichier existant `completed_full_evaluation_final.json` est une **évaluation historique du checkpoint v3**, antérieure à la passe finale de warm-start des paramètres HME. Il ne mesure pas le checkpoint d'inférence final.
5. Le VPU livré est un planificateur logiciel ; aucune implémentation d'accélérateur physique n'est incluse.
6. Restent également à faire : pré-entraînement depuis zéro, réplication multi-seed, évaluation externe/OOD, évaluation de génération par des humains et revue de sécurité indépendante.

### Reproduire le benchmark final non terminé

Depuis la racine du paquet, après avoir régénéré le corpus dérivé à partir des sources privées du propriétaire (le corpus brut n'est volontairement pas livré) :

```bash
python -m pip install -r requirements.txt
python scripts/build_corpus.py --help
python scripts/evaluate_complete.py \
  --checkpoint ARCH_ULTIME_complete_final_training.pt \
  --data-root /chemin/absolu/vers/le_corpus_derive_regenere \
  --batch-size 8 --seq-len 96 \
  --latency-repeats 20 --generation-repeats 3 \
  --out reports/completed_full_evaluation_final.json
```

Les options exactes acceptées par `build_corpus.py` sont indiquées par `--help`. Utiliser les mêmes paramètres de génération/split que ceux documentés dans `data/derived_corpus/corpus_manifest.json`, puis vérifier les hashes des données régénérées avant toute comparaison. Si l'évaluation est trop lente, utiliser des batchs plus petits et exécuter les scores validation et test séparément ; ne pas remplacer le test held-out par un sous-ensemble de validation.

## 5. Données et traitement des sources

Les textes JSONL bruts train/validation/test sont exclus car ils reproduisent des extraits des documents privés fournis par le propriétaire. Le paquet conserve les manifestes du corpus, les hashes des sources, la politique de split, les scripts d'entraînement, la provenance des checkpoints et le registre bilingue des sources. Les archives originales et les documents théoriques ne sont pas inclus.

## 6. Licence et publication

Voir `LICENSE.txt` et `LICENSE_FR.txt`. Les conditions personnalisées demandées sont conservées : une autorisation sans redevance peut être envisagée uniquement tant que le revenu agrégé de l'entreprise, toutes sources de revenus confondues, ne dépasse pas 1 000 000 USD ; **tout usage commercial exige toujours un accord écrit préalable signé par Bensalem Nassim**. Le seuil ne confère pas automatiquement de droits commerciaux. Il s'agit d'un modèle de licence personnalisé non approuvé par l'OSI, et non d'un avis juridique.

Aucune publication publique ni téléversement externe n'a été effectué. Le modèle complet officiel ne sera ajouté aux Releases que lorsque l'auteur décidera de le publier.
