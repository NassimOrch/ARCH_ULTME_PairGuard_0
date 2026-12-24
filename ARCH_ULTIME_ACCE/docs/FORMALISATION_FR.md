# ACCE-C-EMB — formalisme de l'implémentation et limites

## 1. Contrat des données

L'encodeur parent ARCH_ULTIME renvoie :
- une représentation fusionnée \(x\in\mathbb R^{B\times T\times d}\),
- quatre vues par position \(V\in\mathbb R^{B\times T\times4\times d}\), dans l'ordre CHAR, ST, EMB, HME.

La configuration sélectionnée utilise \(d=48\), 4 têtes, une dimension de tête de 12, une correction de rang 8, la vue EMB comme base (indice 2), deux blocs ARCH et un contexte de 96.

## 2. Attention causale de base

Le flux de base choisi est \(B_t=x_t+V_{t,\mathrm{EMB}}\). Le module projette Q/K/V avec des couches linéaires LoRA, répartit les tenseurs sur quatre têtes, applique l'attention produit scalaire mise à l'échelle et masque toutes les clés futures \(s>t\). Une dissimilarité Super-Cord apprise est soustraite aux scores avant softmax. Le contexte résultant est \(A_t\).

## 3. Trois branches de correction causales

Pour chaque vue autre que la base \(j\in\{\mathrm{CHAR},\mathrm{ST},\mathrm{HME}\}\), la branche calcule une innovation :
\[
\Delta V^j_t=\operatorname{LN}(V^j_t-W^j_aV^{EMB}_t).
\]
L'innovation est transformée en caractéristiques ELU positives de requête/clé et en valeurs. Les états préfixes sont accumulés :
\[
S_t=\sum_{i\le t}k_i\otimes v_i,\quad z_t=\sum_{i\le t}k_i,
\]
\[
c_t=\frac{q_t^\top S_t}{\max(10^{-6},q_t^\top z_t)}.
\]
Il s'agit d'une attention linéaire causale sur le préfixe. Une porte apprise et une échelle de routage HLCTC pondèrent la correction projetée. Chaque branche est bornée en norme à 25 % au maximum de la norme du contexte de base, et la correction totale est bornée par le budget configuré (0,50 de la norme de base).

Échelle de routage HLCTC :
- route 0 : 1,0 ;
- route 1 : 0,5 ;
- route 2 : 0,0.

La route 2 désactive donc les corrections auxiliaires mais conserve l'attention dense causale de base. Le CRC est ensuite appliqué comme champ préfixe pondéré causal, puis le résultat est projeté.

## 4. Ce qui est réellement intégré

- Entrée à quatre vues (pas d'ACCE/META à cinq vues).
- Attention dense causale multi-têtes de base.
- Trois branches de correction linéaire préfixe.
- Gates de branche apprises, échelle de routage et budgets de norme.
- Dissimilarité Super-Cord dans les scores de l'attention de base.
- CRC causal.
- Projections Q/K/V/sortie de base avec LoRA.

## 5. Incomplétude connue

- Il n'existe pas de vue META indépendante ni de branche de correction META.
- La tête d'incertitude des branches est calculée, mais les valeurs d'incertitude renvoyées ne sont consommées ni par le routage, ni par la perte, ni par la logique de fallback.
- Aucun étage autonome de key-gating dynamique, de pruning des sous-espaces ou de sélection beam variable pilotée par TSN n'est implémenté dans cette branche ACCE.
- L'attention de base et la dissimilarité Corde paire-à-paire sont denses en longueur de séquence ; aucune revendication de complexité sublinéaire n'est applicable.
- L'implémentation ne reproduit pas toutes les variantes ACCE originales d'ARCH 1.0 ni leur recette d'entraînement.

## 6. Entraînement et résultats appariés

L'adaptation sélectionnée initialise tous les poids compatibles par forme depuis le checkpoint SFT-v1 ARCH_ULTIME et n'entraîne que les paramètres `.attn.`. Le checkpoint final utilise 120 mises à jour, batch 2, séquence 96, graine 20261224 et 48 286 paramètres entraînables. Il a transféré 100 tenseurs compatibles.

Avec le protocole apparié SFT-v1 (mêmes 109 lignes de validation et 126 lignes de test ; 96 octets ; batch 1 ; CPU/un thread ; 5 échauffements ; 200 forwards mesurés) :
- baseline ARCH CE test/octet : 2,398944 ; latence médiane forward 7,9995 ms.
- ACCE-C-EMB CE test/octet : 2,414107 ; latence médiane forward 11,8724 ms.
- Transformer CE test/octet : 2,758832 ; latence médiane forward 0,5122 ms.

La branche ACCE est environ 0,63 % moins bonne sur la CE test que la baseline ARCH et 48,4 % plus lente en latence médiane forward. Ne l'activez pas par défaut. Les métriques ne mesurent ni la qualité des réponses évaluée par des humains ni la génération end-to-end.

## 7. Critères d'acceptation pour les travaux futurs

Avant d'affirmer que l'adaptation est complète ou supérieure, ajouter la vue indépendante manquante uniquement si la source formelle définit ses données et sa sémantique ; ajouter un test strict de causalité/absence de fuite future ; connecter les sorties d'incertitude à une politique explicite ; entraîner sur suffisamment de données autorisées et plusieurs graines ; évaluer sur des données externes tenues à l'écart ; rapporter la mémoire de pointe ainsi que la latence de génération end-to-end.
