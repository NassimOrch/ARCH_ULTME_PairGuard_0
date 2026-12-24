# ARCH_ULTIME — formalisme de l'architecture, flux causal et traçabilité des sources

**Version :** 0.9.0-research  
**Base d'audit :** paquet fourni par l'utilisateur et son corpus théorique ARCH ; les sources sont référencées par leur nom dans `SOURCE_REFERENCES_EN_FR.md` et ne sont pas redistribuées ici.  
**Statut :** implémentation partielle d'une proposition plus large ; aucune preuve de fidélité théorique complète.

## 1. Notation et périmètre

Soit un lot d'identifiants octet \(X\in\{0,\ldots,258\}^{B\times T}\), où 0–255 représentent les octets UTF-8, 256 PAD, 257 BOS et 258 EOS. Le contexte configuré est \(T\leq96\). Le modèle actuel prédit le prochain octet de façon autorégressive ; son objectif d'entraînement est l'entropie croisée next-byte. Ce n'est pas un grand modèle fondamental pré-entraîné.

## 2. Construction des vues d'entrée

Pour chaque position \(t\), quatre flux sont construits :

- \(C_t=E_C(x_t)\), embedding octet/caractère ;
- \(S_t=E_S(\operatorname{type}(x_t))\), type structurel à six classes ;
- \(E_t=E_E(x_t)\), embedding octet séparé ;
- \(H_t=\tfrac12(\operatorname{Conv}_{3}^{causale}(E)_t+\operatorname{Conv}_{7}^{causale}(E)_t)\), vue HME courte/longue causale.

Les convolutions utilisent un padding uniquement à gauche. Avec un masque de vue binaire ou tronqué \(m_{t,j}\), le code réalise une moyenne masquée normalisée :

\[
u_t=\frac{\sum_{j\in\{C,S,E,H\}}m_{t,j}V_{t,j}}
{\max(1,\sum_jm_{t,j})},\quad
h_t^{(0)}=\operatorname{LayerNorm}(u_t+P_t).
\]

Il s'agit d'une implémentation à quatre vues. Ce n'est pas l'entrée ACCE à cinq vues du paquet distinct ARCH 1.0 ; la vue META ACCE originale est absente.

## 3. Bloc ARCH et attention

Pour chaque bloc \(l\) :

\[
z^{(l)}=\operatorname{LN}_1(h^{(l)}),\quad
h'^{(l)}=h^{(l)}+\operatorname{AttentionRevers}(z^{(l)}),
\]
\[
h^{(l+1)}=h'^{(l)}+
W_2^{LoRA}\operatorname{GELU}(W_1^{LoRA}\operatorname{LN}_2(h'^{(l)})).
\]

Le modèle configuré possède deux blocs, \(d=48\), une fenêtre causale glissante \(W=24\), \(k=6\) et un rang LoRA de 2. Pour une couche :

\[
Q=XW_Q',\quad K=XW_K',\quad V=XW_V',\qquad
W'=W+\frac{\alpha}{r}BA.
\]

Q/K/V sont projetés une fois par forward de couche et réutilisés dans le chemin sparse et dans un éventuel fallback dense du même forward. Il n'existe aucun cache K/V persistant entre les pas de génération ni aucune réutilisation K/V entre couches.

### 3.1 Score candidat pondéré par CordeDLia

Un encodeur Super-Cord produit des caractéristiques de position, tension, signature, chaleur et confiance. Le code construit une dissimilarité pondérée \(D_{t,s}\) à partir de ces quatre termes géométriques/empreintes, puis calcule :

\[
a_{t,s}=\frac{q_t^\top k_s}{\sqrt d}
-\operatorname{softplus}(\lambda)D_{t,s}.
\]

Seuls les candidats causaux de la fenêtre glissante sont admissibles. Les positions invalides sont masquées avant le top-k. Il s'agit d'une pénalité de dissimilarité apprise ; le code ne démontre pas que CordeDLia satisfait tous les axiomes d'une métrique mathématique.

### 3.2 Agrégation top-k et fallback en cas d'incertitude

L'ensemble sparse est \(I_t=\operatorname{TopK}_{s\in[t-W+1,t]}a_{t,s}\). Il est agrégé par softmax sur les scores sélectionnés :

\[
\tilde h_t=\sum_{s\in I_t}\operatorname{softmax}(a_{t,I_t})_s v_s.
\]

HLCTC transforme la confiance en niveaux 0/1/2 avec les seuils configurés. Une requête passe en fallback si le niveau vaut 2 ou si la marge entre les deux meilleurs scores est inférieure au seuil d'ambiguïté. Le fallback applique une attention exacte sur tout le préfixe causal \(s\leq t\), avec la même pénalité CordeDLia. Aucune position future n'est consultée. Le fallback concerne uniquement les lignes de requête signalées, pas un basculement global.

### 3.3 CRC

Le champ de résonance contextuelle utilise des sommes préfixes causales :

\[
F_t=
\begin{cases}
\frac{\sum_{s\le t}c_s\tilde h_s}{\sum_{s\le t}c_s},
&\sum_{s\le t}c_s>10^{-8},\\
0,&\text{sinon}.
\end{cases}
\qquad
y_t=W_O(\tilde h_t+\sigma(g)F_t).
\]

Le cas de dénominateur nul est traité explicitement. Il s'agit d'une réalisation CRC causale normalisée ; cela ne prouve pas que toutes les variantes CRC à deux indices/multi-modales proposées sont implémentées.

## 4. Contrat d'entraînement et checkpoints

L'entraînement préliminaire inspecté a utilisé :
- 878 segments d'entraînement, 109 de validation et 126 de test interne (1 113 au total) ;
- du texte français dérivé des documents du projet, groupé par section source ;
- 259 symboles octet/contrôle et un contexte de 96 octets ;
- AdamW, graine 20261222, 1 700 mises à jour, batch 8 jusqu'à la mise à jour 650 puis 4 ;
- une phase séparée de fine-tuning supervisé SFT v1 de 300 mises à jour.

Le checkpoint retenu sur validation pour le pré-entraînement est `best_arch.pt` ; celui de SFT v1 est `best_arch_sft.pt`. Les données SFT ne contiennent que 12 items QA (8 entraînement, 2 validation, 2 test). Le paquet comprend des checkpoints sélectionnés et des métadonnées agrégées, mais exclut les corpus bruts et les textes sources. L'entraînement historique exact ne peut donc pas être reproduit à partir de cette archive seule.

## 5. Orchestration ARCH_N et comportement NUCLEUS-6 réel

Le chemin local `ARCHN.respond` réalise les opérations suivantes dans cet ordre :

1. autoriser un identifiant de requête et un principal local ;
2. tokeniser le prompt en octets avec BOS ;
3. tenter éventuellement de récupérer une sortie déterministe mise en cache ;
4. lancer la génération autorégressive en cas d'absence de cache ;
5. calculer une valeur de routage agrégée à partir des métriques récentes de confiance d'attention ;
6. ajouter un événement d'audit contenant les empreintes du prompt et de la réponse.

La classe `NUCLEUS6` fournie est une allowlist de principaux locaux, un contrôle des identifiants anti-rejeu et un journal JSONL chaîné par SHA-256 avec `flush`/`fsync`. Ce n'est pas l'architecture de supervision théorique complète NUCLEUS-6 à six modules ; elle ne contient ni fournisseur d'identité authentifié, ni quorum distribué, ni cycle de vie signé des racines de confiance, ni sandbox système mobile, ni autorité centrale de politique.

Le codec MPS-ADN fourni est une routine classique de compression tensor-train TT-SVD avec fallback selon l'erreur de reconstruction, checksum, ACL et TTL. Il n'est pas connecté au cache K/V de chaque couche. Le cache de sortie n'est utilisé que dans les conditions d'inférence déterministes (`temperature <= 0`). Aucun avantage de calcul quantique n'est revendiqué.

## 6. Matrice de traçabilité sources-code

| Mécanisme proposé / famille de sources | Implémentation observée | État |
|---|---|---|
| Quatre vues CHAR/ST/EMB/HME dans l'implémentation ARCH_ULTIME actuelle | Quatre embeddings/caractéristiques ; HME par convolutions causales paddées à gauche ; fusion masquée normalisée | Implémenté et utilisé causalement |
| ACCE à cinq vues décrit dans ARCH 1.0 | Le paquet distinct ARCH 1.0 contient un autre modèle/tokenizer et son propre code à cinq vues | Non porté à l'identique dans ARCH_ULTIME |
| Score Super-Cord / CordeDLia | Caractéristiques Cord et dissimilarité pondérée influencent les scores d'attention | Partiel ; axiomes de métrique non démontrés |
| Attention sparse/top-k locale | Fenêtre causale glissante W=24 et top-k fixe=6 | Implémenté |
| Fallback causal exact | Niveau d'incertitude ou marge de score remplace la ligne sparse par tout le préfixe causal | Implémenté et utilisé causalement |
| Champ CRC causal | Moyenne pondérée préfixe avec cas nul explicite et gate appris | Réalisation partielle |
| Pré-calcul KV | Projections Q/K/V calculées une fois par forward de couche et réutilisées dans sparse/fallback | Partiel ; aucun cache persistant ou inter-couches |
| Key-gating dynamique | Aucun gate appris ne supprime les clés avant projection d'attention | Absent |
| Pruning des sous-espaces HLCTC_s | Aucun masque de sous-espace appris/sélectionné ne restreint les sous-espaces K/V | Absent |
| Beam-gating variable piloté par TSN-Core | Top-k fixe ; aucun \(\gamma\) dynamique choisi selon la criticité TSN | Absent |
| Routage d'attention multi-chemins | Un seul chemin d'attention par bloc ; aucun chemin parallèle \(P_i\) avec contrôleur \(\alpha_i\) appris | Absent |
| NUCLEUS-6 à six modules (TSN, Mobile Sandbox, Phase-0, COF, ADN_emb_com, HLCTC) | Allowlist locale, anti-rejeu et chaîne de hash uniquement dans ARCH_N | Incomplet / largement absent |
| MPS-ADN / TT-SVD | Codec classique avec fallback et métadonnées | Implémenté comme utilitaire, pas comme stockage K/V par couche |
| HME/SHMEF, PQ/HNSW, VPU et optimisations matérielles associées | Pas de composants actifs correspondants dans le graphe du modèle livré | Absents ou non démontrés |
| LoRA | Branches additives de faible rang présentes ; le pré-entraînement et le SFT historiques ont entraîné tous les poids | Implémenté, mais pas d'entraînement LoRA uniquement |
| Provenance des données | Manifeste du corpus dérivé des sources et métadonnées de partition | Partiel ; données brutes exclues |

## 7. Décision concernant les optimisations

Les mécanismes ci-dessous sont des pistes expérimentales raisonnables, pas des modifications validées par défaut :

- Le key-gating dynamique et le pruning des sous-espaces exigent des ablations prouvant que les clés/caractéristiques supprimées ne dégradent pas la perte ou la génération sur des données tenues à l'écart.
- Le beam-gating variable exige un signal de criticité TSN défini et calibré ainsi qu'un fallback exact sûr.
- Le routage multi-chemins implique du calcul supplémentaire et un contrôleur appris ; il doit être comparé sous le même budget de paramètres et de latence.
- Le cache KV persistant n'est utile qu'après définition d'un contrat de validité pour chaque couche, position, état tokenizer et version du modèle. La réutilisation inter-couches ne peut pas être supposée car chaque couche possède des projections différentes.
- Les moniteurs NUCLEUS-6 nécessitent des modèles de menace explicites, l'enrôlement des racines de confiance, des identités authentifiées, un comportement fail-closed, un stockage d'audit externe et des tests adversariaux avant toute revendication de sécurité de production.
- Les pourcentages de gain annoncés dans les équations sources sont des objectifs de conception, pas des résultats mesurés de ce paquet.

Ces modules n'ont pas été ajoutés silencieusement au graphe neuronal : les insérer sans entraînement, ablation, tests d'invariance et évaluation appariée qualité/latence produirait une implémentation nominale, pas une version fidèle validée.

## 8. Conclusions de l'évaluation

La comparaison de pré-entraînement fournie montre une entropie croisée octet interne plus faible pour ARCH que pour le Transformer compact, mais le Transformer est beaucoup plus rapide sur CPU. Les deux modèles sont petits et entraînés sur un corpus dérivé du projet. L'évaluation source signale des générations neuronales incohérentes et indique explicitement que le critère de qualité conversationnelle n'est pas satisfait. Le statut correct est `RESEARCH_ONLY`, et non « prêt pour la production ».

L'adaptation ACCE-C-EMB à quatre vues est évaluée dans `ARCH_ULTIME_ACCE/reports/matched_evaluation_seq96_200runs.json`. Avec ce protocole SFT apparié, son CE test est 2,4141 contre 2,3989 pour la baseline ARCH (moins bon), et sa latence médiane forward est de 11,872 ms contre 7,9995 ms (+48,4 %). Le Transformer est bien plus rapide (0,512 ms) avec un CE test plus élevé (2,7588). ACCE-C-EMB reste donc une expérience optionnelle et n'est pas activée par défaut.

## 9. Règle de contrôle de modification pour achever le modèle

Un mécanisme ne peut être marqué « implémenté intégralement » que si tous les éléments suivants existent :
1. définition formelle et invariants explicites ;
2. implémentation sur le chemin réel d'entraînement/inférence ;
3. tests unitaires de causalité, cas limites, modes d'échec et absence de contournement ;
4. ablation démontrant que le module influence les sorties comme prévu ;
5. entraînement ou calibration adaptés à ses nouveaux paramètres ;
6. rapports appariés de latence/mémoire/qualité sur validation et données test/OOD intactes ;
7. configuration versionnée, métadonnées de checkpoint et hachage source.

Un test unitaire réussi ne suffit pas à établir la fidélité théorique ou la qualité du modèle.
