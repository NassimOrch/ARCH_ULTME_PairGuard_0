# PairGuard_arch_v_0 — formalisation technique et contrat de sécurité

**Version :** 0.1.0 — **Statut :** prototype de recherche, local, non certifié  
**Auteur indiqué dans le projet :** Bensalem Nassim

## 1. Objet et limites du système

PairGuard_arch_v_0 combine une analyse d'observations manuelles typées (PairGuard 2.0) et une orchestration de sécurité inspirée des six modules NUCLEUS‑6 décrits dans les documents ARCH. L'application ne se connecte pas à WhatsApp, Meta, au réseau, aux téléphones ou aux comptes. Elle ne lit aucun message, ne décode aucun QR, ne collecte aucun OTP, n'accède pas aux contacts et n'exécute aucune action d'administration. Les sondes sont des questions d'observation visuelle que l'utilisateur ou un témoin autorisé renseigne.

Le système produit un niveau de revue, jamais une certification de sécurité. `NO_ANOMALY_OBSERVED` signifie uniquement qu'aucun signal positif n'a été enregistré dans les observations fournies ; cela ne prouve pas qu'un compte ou appareil est sûr.

## 2. Domaine formel et événements

Soient :
- \(P\) l'ensemble fini des sondes déclarées ;
- \(C\) l'ensemble des contextes d'observation (plateforme, version, langue, méthode de capture) ;
- \(Y_p\) l'ensemble des valeurs autorisées pour la sonde \(p\) ;
- \(S=\{OBSERVED, PARTIAL, UNKNOWN, UNAVAILABLE, ERROR, SKIPPED, REDACTED\}\) les états épistémiques ;
- \(E\) l'ensemble des événements typés.

Un événement est le tuple :

\[
e=(id,sid,n,a,p,s,y,u,t_o,t_c,r,c)
\]

où `id` est l'identifiant d'événement, `sid` la session, \(n\) le numéro de séquence, \(a\) une référence pseudonyme de compte, \(p\in P\) la sonde, \(s\in S\) le statut, \(y\in Y_p\cup\{\bot\}\) la valeur, \(u\) l'incertitude, \(t_o\) l'heure observée, \(t_c\) l'heure de capture, \(r\) la provenance déclarée et \(c\in C\) le contexte.

**Contrat épistémique :** seule une valeur `OBSERVED` avec `NONE_REPORTED` contraint directement l'ensemble des hypothèses. Pour tous les autres statuts, \(y=\bot\). L'absence de donnée ne devient jamais une observation négative. Les événements de contextes ou de sessions différents ne sont jamais fusionnés.

Les champs sensibles ou non nécessaires ne sont pas autorisés dans le schéma. L'identifiant de compte est un pseudonyme SHA‑256/HMAC local ; un alias ressemblant à un numéro de téléphone est refusé par contrat dans le code de la version précédente de PairGuard et doit rester exclu des entrées v0.

## 3. Empreinte multi-facettes et quotient

Une sonde possède une facette \(f(p)\) et une échelle \(\ell(p)\). L'empreinte d'une session est :

\[
I^{c}_{G}(x)=\left(I_{inv},I_{int},I_{acc},I_{ctx},I_{prov}\right)
\]

Les facettes sont inventaire, interaction, compte, contexte et provenance. Chaque entrée conserve son statut épistémique et son échelle. Une empreinte n'est comparable qu'à contexte identique et à schéma/versions compatibles.

Pour une projection d'observation \(\Phi^c_P:X\to Y\), l'équivalence est :

\[
x\sim^c_P x' \iff \Phi^c_P(x)=\Phi^c_P(x').
\]

L'égalité est exacte dans le protocole observé ; elle ne signifie pas identité des états réels. L'empreinte définit une partition empirique des états observables, pas une reconstitution du compte ou du terminal.

Une propriété \(q:X\to Z\) est identifiable à travers \(\Phi\) si et seulement si elle est constante sur chaque fibre :

\[
\forall x,x',\;\Phi(x)=\Phi(x')\Rightarrow q(x)=q(x').
\]

Sinon, le système doit déclarer `NON_IDENTIFIABLE`/`INCONCLUSIVE` et ne pas choisir arbitrairement une hypothèse.

## 4. Hypothèses et choix minimax des sondes

Soit \(H\) un ensemble fini de \(1\) à \(128\) hypothèses explicites. Une observation certaine élimine uniquement les hypothèses qui la contredisent. Aucun a priori probabiliste n'est ajouté.

Pour une sonde autorisée \(p\), de coût strictement positif \(c_p\), définissons :

\[
W(p)=\max_y|\{h\in H:h(p)=y\}|,\qquad
G(p)=\frac{|H|-W(p)}{c_p}.
\]

Le compilateur choisit \(\arg\max_p G(p)\), avec départage lexicographique déterministe. Il ne lance jamais la sonde : il propose une observation manuelle qui doit être réalisée séparément par une personne autorisée. Si aucune sonde ne sépare les hypothèses, le résultat est `NO_SEPARATING_PROBE`.

## 5. Trajectoire et temporalité

L'ordre de séquence et les horodatages observé/capturé sont conservés séparément. Les trous de séquence, retards de capture et régressions temporelles sont des anomalies de qualité des données ; ils ne sont pas réparés par interpolation. Le système ne déduit pas de causalité à partir d'une simple succession.

L'état courant (dernière observation par sonde) et la trajectoire complète sont deux objets distincts. Une empreinte d'état ne doit pas être substituée à une empreinte de trajectoire.

## 6. Intégrité des preuves : ledger et signatures

Chaque enregistrement est canonisé en JSON déterministe, chaîné au hash précédent et signé par Ed25519 :

\[
h_i=SHA256(CJSON(b_i)),\quad
\sigma_i=Ed25519.Sign(sk,h_i).
\]

Le corps inclut le numéro de séquence, l'identifiant d'événement, l'horodatage de création, le type, la charge utile, le hash précédent et l'identifiant de clé. L'écriture est verrouillée, append-only au niveau applicatif et suivie de `fsync`. Les identifiants rejoués, séquences rompues, hashes incorrects et signatures invalides font échouer la vérification.

Un checkpoint signé peut être stocké hors du workspace. La vérification compare le hash exact du préfixe journalisé au checkpoint afin de détecter une troncature ou une bifurcation antérieure au point de contrôle. Un checkpoint conservé sur le même disque et sous le même contrôle n'est pas une défense contre une compromission coordonnée.

**Portée de la signature :** elle atteste l'intégrité après ingestion et l'usage de la clé locale configurée. Elle ne prouve ni la vérité de l'observation, ni l'identité réelle de son auteur, ni l'attestation matérielle de l'appareil. Le déploiement réel exige une distribution indépendante des clés publiques, une gestion externe des secrets, un stockage de sauvegarde isolé et une revue cryptographique.

## 7. NUCLEUS‑6 : six modules et flux

Le flux cible est :

`Observation → TSN‑Core → Ghost/log → Mobile Sandbox → Phase‑0 → ADN_emb_com Auditor → HLCTC Immunity Policy → COF`

### 7.1 TSN‑Core

Il consomme des signaux normalisés \(S_L,S_C,S_H\in[0,1]\) et calcule :

\[
S=0.60S_L+0.25S_C+0.15S_H.
\]

C'est un indice de politique, **pas une probabilité calibrée**. Convention d'implémentation sans chevauchement : LOW \([0,.25)\), MED \([.25,.50)\), HIGH \([.50,.75)\), CRIT \([.75,1]\). Les seuils reprennent la table des documents ARCH ; l'usage d'intervalles semi-ouverts fixe l'ambiguïté aux bornes partagées.

### 7.2 Mobile Sandbox

La version v0 fournit une quarantaine **logique dans l'application**, avec motif, date et expiration. Elle n'isole pas un processus OS, un téléphone, un compte ou un réseau. La libération nécessite une autorisation explicite du contrôleur HLCTC.

### 7.3 Phase‑0

Le vérificateur vérifie les paquets PoO signés Ed25519 par des identifiants de clés distincts et approuvés, l'âge temporel, le sujet et le hash source communs. Le quorum est configurable. Dans cette version, le vérificateur est local : aucune réplication réseau ni consensus distribué n'est exécuté. Un quorum n'est crédible que si les clés de confiance sont enrôlées indépendamment et si leurs détenteurs sont réellement indépendants.

### 7.4 COF

Cycle de vie :
`ABSENT → EPHEMERAL → SEMI-ACTIVE → ACTIVE → ARCHIVED → ABSENT`.

- `EPHEMERAL → SEMI-ACTIVE` : compteur d'utilisation \(N_{use}\ge5\).
- `SEMI-ACTIVE → ACTIVE` : \(L_{rec}<0.12\) et score de risque inférieur à MED (soit \(S<0.50\)).
- `ACTIVE → ARCHIVED` : absence d'utilisation pendant au moins 7 jours et `refcount=0`.
- `ARCHIVED → ABSENT` : compteur d'utilisation courant nul et plus de 30 jours depuis l'archivage, avec `refcount=0`.

Chaque transition critique exige un bail nommé, une génération attendue (compare-and-swap) et une référence cohérente. Un compteur de références positif empêche l'archivage/suppression prématurés. `N_use` est remis à zéro lors de l'archivage pour représenter l'utilisation courante, pas le cumul historique.

### 7.5 ADN_emb_com Auditor

L'auditeur v0 valide un hash canonique de manifeste, l'identifiant d'une projection et des poids finis, non négatifs, dont la somme vaut 1. Il ne certifie pas une reconstruction d'embeddings ni une qualité sémantique ; l'ADN réel d'un tenseur, son erreur de reconstruction et sa version doivent être ajoutés avant tout usage de cache/poids de production.

### 7.6 HLCTC Immunity Policy

LOW : journalisation Ghost. MED : quarantaine logique. HIGH : vérification Phase‑0. CRIT : revue humaine et quarantaine préventive. Si le quorum requis n'est pas valide, l'action est `HOLD_FOR_REVIEW`. Aucun bannissement, révocation de PKI, suppression de données ou action externe n'est automatique dans v0. Ces opérations nécessitent une procédure distincte, autorisée et auditée.

## 8. Contrat de non-action et sûreté

Le code n'appelle aucun service externe et ne réalise aucune sonde. Toutes les entrées sont déclaratives. Les effets autorisés sont la validation, le calcul local, la journalisation signée et la quarantaine logique interne. Sont interdits : connexion de compte, accès aux messages/contacts, lecture d'OTP, QR ou jetons, contrôle d'appareil, envoi de message, écriture sur un compte tiers.

## 9. Matrice de validation et limites

- Tests fournis : schéma d'événement, UNKNOWN préservé, contexte non fusionné, minimax non exécutant, non-identifiabilité, chaîne Ed25519, anti-rejeu, troncature via checkpoint hors workspace, quorum, bail/CAS/compteur COF, quarantaine logique.
- Limites : prototype local ; pas de test terrain WhatsApp ; pas de validation empirique des poids TSN ; pas de red team indépendante ; pas de PKI entreprise/HSM ; pas de sandbox OS ; pas de consensus distribué ; aucune mesure de taux de faux positifs/négatifs.
- Le test unitaire ne démontre pas la sécurité réelle ou la justesse de chaque hypothèse théorique.

## 10. Traçabilité des sources examinées

Références de travail principales :
- PairGuard 2.0.1 : `README_EN.md`, `docs/FORMAL_MODEL_V2_FR_EN.md`, `docs/ARCHITECTURE_V2_FR_EN.md`, `docs/DATA_CONTRACT_V2.md`, `docs/SECURITY_AND_ASSURANCE_FR_EN.md`, `docs/THREAT_MODEL_V2.md`, `docs/THEORY_TRACEABILITY_FR_EN.md`, `docs/OPEN_ISSUES_FR_EN.md`.
- Théories : `DDD_Base_theorie_des_empreintes_complete_order_5.tex`, `NGeGenBrain_observation_formalisme_full_0.tex` et bundle `observation_formalisme_full_0_bundle.zip`, `th_sondes_core_1.tex`, `theorie_programation_compositionnelle_3.tex`, `theorie_programation_compositionnelle_NG_0.tex`, `eGenBrain_1.tex`, `EX12_FINAL_SCIENTIFIC_REPORT.tex`, familles PCH et rapports d'expériences. Le catalogue complet, noms, tailles, titres extraits et SHA‑256 est dans `SOURCE_INVENTORY`.
- ARCH : `ARCH_ultimate_model_EN.md`, `Arch_1_0.tex`, `Arch_2_0.tex`, versions corrigées et section NUCLEUS‑6. L'implémentation d'ARCH reste un projet séparé ; v0 n'incorpore pas l'architecture de génération ARCH.

La formalisation n'établit pas que tous les documents théoriques sont démontrés. Elle retient les mécanismes compatibles avec une preuve et une implémentation locale ; les extensions expérimentales, quantiques et neurales ne sont pas dans la chaîne de décision.
