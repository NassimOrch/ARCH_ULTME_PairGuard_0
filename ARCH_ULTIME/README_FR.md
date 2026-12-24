# ARCH_ULTIME — livraison de recherche avec graphe complet

**Identifiant de version :** `ARCH_ULTIME_COMPLETE_RESEARCH_V1`  
**Checkpoint du modèle :** `artifacts/checkpoints/ARCH_ULTIME_complete_final_inference.pt`  
**Checkpoint d'entraînement :** `artifacts/checkpoints/ARCH_ULTIME_complete_final_training.pt`  
**Désignation de l'auteur fournie par le propriétaire du projet :** Bensalem Nassim.

## Qu'est-ce qu'ARCH_ULTIME ?

ARCH_ULTIME est un modèle autoregressif de recherche compact, au niveau octet, accompagné de son architecture runtime. Cette livraison contient l'implémentation exécutable actuelle des mécanismes associés au corpus théorique ARCH fourni : gating adaptatif de l'attention, sélection hiérarchique de sous-espaces, routage du beam piloté par TSN, attention multi-chemins, cache KV partagé/par couche, supervision logicielle NUCLEUS-6, opérateurs HME/SHMEF, structures PQ/HNSW et planificateur logiciel de ressources VPU.

Le paquet contient le code Python exécutable, les configurations, les tests, les scripts d'entraînement et d'évaluation, les poids du modèle, les formalismes et le registre des sources en français et en anglais, ainsi que les manifestes SHA-256. Les documents théoriques originaux et leurs extractions textuelles brutes sont exclus.

## Carte des mécanismes

- **Dynamic Key Gating :** gating sigmoïde appris et seuils par couche calibrés sur validation.
- **HLCTC_s Subspace Pruning :** dimensions actives sélectionnées pour les chemins `forward` complet et incrémental ; la purge est appliquée.
- **TSN-Core Beam-Gating :** le risque runtime pilote la largeur du beam/la route et le repli de sécurité.
- **Attention multi-chemins :** chemins local, partagé, préfixe et décroissance combinés dans la sortie d'attention.
- **Réutilisation KV :** projection K/V partagée avant la boucle des couches ; cache KV par couche pour le décodage incrémental, avec contexte borné et recalage des positions.
- **NUCLEUS-6 :** six rôles logiciels (TSN-Core, Mobile Sandbox, Phase-0, COF, auditeur ADN_emb_com, politique immunitaire/HLCTC), état/preuves signés, contrôles Ed25519, anti-rejeu, chaîne d'intégrité, cycle COF, rotation et persistance des clés.
- **HME/SHMEF :** groupes hiérarchiques actifs et opérateurs produit scalaire, corrélation, AND/OR sémantiques, projection dimensionnelle et mise à jour contextuelle sur les dimensions DperD.
- **PQ/HNSW :** codes quantifiés par produit et shortlist par graphe hiérarchique en mémoire, suivi d'un reranking des candidats.
- **VPU :** planification logicielle des budgets de clés actives, chemins et threads.

Ce sont des implémentations logicielles de recherche. Le VPU n'est pas un accélérateur matériel physique. NUCLEUS-6 n'est pas une frontière de sécurité certifiée indépendamment, un HSM, un TEE ou une sandbox OS. L'index HNSW est un petit index de recherche en mémoire, pas une base vectorielle de production. Voir `docs/ETAT_FINAL_IMPLEMENTATION_FR.md` et `docs/FINAL_IMPLEMENTATION_STATUS_EN.md` pour les limites et les preuves.

## Installation

Python 3.10 ou supérieur est requis. Depuis la racine du paquet :

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

L'environnement testé utilisait Python 3.13 et PyTorch CPU. Une compilation de PyTorch compatible avec la plateforme peut être nécessaire.

## Exécuter le modèle

Le script charge par défaut le checkpoint d'inférence final :

```bash
python scripts/run_inference.py \
  --prompt "Explique l'architecture ARCH_ULTIME." \
  --max-new-tokens 120 \
  --temperature 0.8 \
  --top-p 0.9
```

Pour utiliser un autre checkpoint, fournir `--checkpoint NOM_DU_FICHIER`. Le wrapper d'inférence appelle l'autorisation NUCLEUS locale et écrit une entrée d'audit locale chaînée par hash. Garder le journal privé ; ne pas mettre de secrets ou de données personnelles dans les prompts.

Il s'agit d'un petit modèle de recherche, pas d'un assistant généraliste. La qualité des sorties peut être fragmentaire et n'est pas certifiée par la perte au niveau octet.

## Tests et vérification des fichiers

```bash
python verify_package.py
PYTHONPATH=src python -m pytest -q -p no:cacheprovider tests
```

Au moment de cette remise, la suite du paquet a rapporté **57 tests réussis**. Les paquets séparés ont rapporté 18 tests PairGuard et 20 tests ACCE. Les tests unitaires et d'intégration établissent uniquement les invariants testés ; ils ne prouvent ni la complétude théorique, ni la généralisation, ni une certification de sécurité.

## Entraînement et données

Le modèle final a subi un **fine-tuning avec reprise de 1 000 mises à jour cumulées**, après l'ajout des derniers paramètres entraînables HME. Il ne s'agit pas d'un pré-entraînement depuis une initialisation aléatoire. La meilleure cross-entropy octet du sous-ensemble de validation suivi est 2,293501214834111 sur un sous-ensemble de 16 lignes (7 073 octets/tokens valides) à l'étape 1 000. Ce chiffre ne constitue pas un score de validation ou de test complet.

Les textes bruts JSONL train/validation/test sont volontairement exclus, car ils contiennent des extraits des documents privés du propriétaire. `data/derived_corpus/corpus_manifest.json` conserve les hashes des sources, la méthode de découpage et le nombre de lignes. Le script `scripts/build_corpus.py` peut reconstruire le corpus dérivé à partir des fichiers privés du propriétaire. Consulter ses options avec :

```bash
python scripts/build_corpus.py --help
```

L'évaluation held-out complète du checkpoint final exact **n'a pas abouti** dans l'environnement de création. Le fichier antérieur `reports/completed_full_evaluation_final.json` est une évaluation historique du checkpoint v3, antérieure au dernier fine-tuning HME ; ce n'est pas un benchmark du checkpoint final. Aucun score CE final sur test, aucune latence end-to-end finale ni comparaison finale avec le Transformer ne sont revendiqués. Le point d'arrêt exact et une commande de reproduction figurent dans `docs/ETAT_FINAL_IMPLEMENTATION_FR.md`.

## Contenu du paquet

- `src/arch_ultime/` : modèle, attention adaptative, cache partagé/par couche, HME, PQ/HNSW, sécurité NUCLEUS, VPU, orchestration et tokenizer.
- `scripts/` : inférence, construction du corpus, entraînement, calibration et évaluation.
- `configs/` : paramètres du modèle, seuils runtime calibrés et politique de sécurité locale.
- `artifacts/checkpoints/` : checkpoint final d'inférence, checkpoint d'état d'entraînement et checkpoints historiques.
- `reports/` : résultats d'entraînement/calibration et évaluations historiques, clairement délimités dans le rapport final.
- `docs/` : formalismes bilingues, traçabilité, registre des sources, tests, rapport d'incident et état final de l'implémentation.
- `data/` : manifestes des sources et du corpus uniquement ; le texte JSONL brut est exclu.
- `SHA256SUMS.txt` : manifeste d'intégrité du paquet.

## Licence et publication

Voir `LICENSE.txt` et `LICENSE_FR.txt`. Les conditions personnalisées demandées sont conservées : une autorisation sans redevance peut être envisagée uniquement tant que le revenu agrégé de l'entreprise, toutes sources de revenus confondues, ne dépasse pas 1 000 000 USD ; **tout usage commercial exige toujours un accord écrit préalable signé par Bensalem Nassim**. Le seuil ne confère pas automatiquement de droits commerciaux. Il s'agit d'un modèle de licence personnalisé, non approuvé par l'OSI, qui doit être examiné par un juriste qualifié.

Le modèle complet officiel et toute publication publique paraîtront dans les Releases uniquement lorsque l'auteur décidera de les publier. Aucune publication publique ni téléversement externe n'a été effectué pour cette remise.
