# Model card / Fiche modèle — ARCH_ULTIME

## Model / Modèle
ARCH_ULTIME is a compact byte-level autoregressive research model with two ARCH blocks and a 96-byte context. The final inference checkpoint is `artifacts/checkpoints/ARCH_ULTIME_complete_final_inference.pt`.

ARCH_ULTIME est un modèle autoregressif de recherche compact au niveau octet, avec deux blocs ARCH et un contexte de 96 octets. Le checkpoint final d'inférence est `artifacts/checkpoints/ARCH_ULTIME_complete_final_inference.pt`.

## Architecture mechanisms / Mécanismes
The executable research implementation includes Dynamic Key Gating, HLCTC_s subspace pruning, TSN-Core beam control, four-path attention, shared and per-layer KV cache, six NUCLEUS-6 software roles, HME/SHMEF operators, PQ/HNSW candidate retrieval, and a VPU software resource planner. Detailed mapping and boundaries are in `FINAL_IMPLEMENTATION_STATUS_EN.md` and `ETAT_FINAL_IMPLEMENTATION_FR.md`.

L'implémentation logicielle de recherche comprend Dynamic Key Gating, le pruning HLCTC_s, le contrôle du beam par TSN-Core, l'attention à quatre chemins, le cache KV partagé et par couche, les six rôles logiciels NUCLEUS-6, les opérateurs HME/SHMEF, la récupération de candidats PQ/HNSW et un planificateur logiciel de ressources VPU. Les correspondances et limites détaillées sont dans `FINAL_IMPLEMENTATION_STATUS_EN.md` et `ETAT_FINAL_IMPLEMENTATION_FR.md`.

## Training / Entraînement
The final graph received 1,000 cumulative warm-start fine-tuning updates after HME trainable parameters were added. It was not trained from scratch. The best tracked byte cross-entropy on a 16-row validation subset was 2.293501214834111 at update 1,000.

Le graphe final a reçu 1 000 mises à jour cumulées de fine-tuning avec reprise, après ajout des paramètres HME entraînables. Il n'a pas été entraîné depuis zéro. La meilleure cross-entropy octet suivie sur un sous-ensemble de validation de 16 lignes était de 2,293501214834111 à l'étape 1 000.

## Intended use / Usage prévu
Research, reproducibility, architecture experiments, and local inference demonstrations. Not intended as a production assistant or safety-critical component.

Recherche, reproductibilité, expérimentation architecturale et démonstration d'inférence locale. Non destiné à être un assistant de production ni un composant critique de sécurité.

## Limitations / Limites
- Final held-out evaluation of the exact final checkpoint is incomplete.
- No external/OOD benchmark, multi-seed study or human-rated generation study was completed.
- The VPU is software resource planning, not a physical accelerator.
- NUCLEUS-6 is a local software control plane, not an independent production security certification.
- HNSW is a small in-process research index.
- The raw derived corpus is excluded because it contains excerpts from the owner's private source documents.

- L'évaluation held-out finale du checkpoint exact n'est pas terminée.
- Aucun benchmark externe/OOD, essai multi-seed ou évaluation humaine des générations n'a été réalisé.
- Le VPU est une planification logicielle de ressources, pas un accélérateur physique.
- NUCLEUS-6 est un plan de contrôle logiciel local, pas une certification de sécurité de production indépendante.
- HNSW est un petit index de recherche en mémoire.
- Le corpus dérivé brut est exclu car il contient des extraits des documents privés du propriétaire.
