
> **Update 2026-12-24 — supersedes the ARCH_ULTIME gap status below:** Sections 3 and 4 first describe the *supplied pre-reconstruction implementation*. Since that audit, the `ARCH_ULTIME_COMPLETE_RESEARCH_V1` source tree has been extended with executable Dynamic Key Gating, HLCTC_s pruning, TSN beam control, four-path attention, shared/per-layer KV caching, six NUCLEUS-6 software roles, HME/SHMEF operators, PQ/HNSW candidate retrieval and VPU software resource planning. The updated implementation is tested (57 ARCH tests pass) and documented in `ARCH_ULTIME/docs/FINAL_IMPLEMENTATION_STATUS_EN.md` and `ARCH_ULTIME/docs/ETAT_FINAL_IMPLEMENTATION_FR.md`. Those documents supersede the original missing-mechanism disposition for the **current v1 research graph**. Important boundaries remain: VPU is software-only; NUCLEUS is not production-certified; HNSW is a small in-process research index; the final held-out benchmark for the final 1,000-update checkpoint has not completed. Do not reuse earlier v3 evaluation numbers as final-v1 metrics.

> **Mise à jour du 24-12-2026 — remplace le statut des lacunes ARCH_ULTIME ci-dessous :** les sections 3 et 4 décrivent d'abord l'implémentation fournie *avant reconstruction*. Depuis cet audit, l'arborescence `ARCH_ULTIME_COMPLETE_RESEARCH_V1` a reçu des implémentations exécutables de Dynamic Key Gating, HLCTC_s, TSN Beam-Gating, attention à quatre chemins, cache KV partagé/par couche, six rôles logiciels NUCLEUS-6, opérateurs HME/SHMEF, recherche de candidats PQ/HNSW et planification logicielle VPU. Cette version passe 57 tests ARCH et est documentée dans `ARCH_ULTIME/docs/FINAL_IMPLEMENTATION_STATUS_EN.md` et `ARCH_ULTIME/docs/ETAT_FINAL_IMPLEMENTATION_FR.md`. Ces documents remplacent le premier constat de mécanismes manquants pour le **graphe de recherche v1 actuel**. Limites importantes : VPU logiciel uniquement ; NUCLEUS non certifié pour la production ; HNSW est un petit index de recherche en mémoire ; le benchmark held-out final du checkpoint entraîné 1 000 mises à jour n'a pas abouti. Ne pas réutiliser les chiffres d'évaluation v3 comme métriques de la v1 finale.

---

# Model-by-model audit matrix / Matrice d'audit modèle par modèle

**Scope:** source archive `ARCH_ULTIME_PairGuard.rar`, backup archive `arch_ultime_backup.rar`, prior implementation, theory bundle, and embedded releases.  
**Status:** source-grounded engineering audit; it does not certify scientific novelty, authorship, patentability or production readiness.

## 1. PairGuard 2.0.1 — supplied model / modèle fourni

**Source references:** `PairGuard_GhostPairing_Defense_2.0.1_ResearchOnly.zip`, plus the `theories/` fingerprint, observation, probe and eLLM theory families.

The supplied PairGuard line is an evidence-first, locally operated observation/review model. Its core contract preserves epistemic distinctions between observed, partial, unknown, unavailable, error, skipped and redacted observations. Its theory family addresses multi-facet fingerprints, observational equivalence, identifiability, temporal trajectories and probe distinguishability. Missing information is not a negative observation. The system does not independently access WhatsApp/Meta, messages, devices, contacts, QR codes or OTPs.

**Disposition:** retained as a separate conceptual source; `PairGuard_arch_v_0` is a separately implemented local research prototype, not a rename or direct redistribution of the supplied ZIP. The new implementation adds typed validation, fingerprint/identifiability functions, deterministic minimax manual-probe selection, a signed append-only local evidence ledger and six NUCLEUS-6-inspired review roles. Tests: 18 passed. No field study or production security certification.

## 2. ARCH_1.0 and ACCE — supplied model / modèle fourni

**Source references:** `ARCH_1_0_ACCE_RELEASE.zip`, `Arch_1_0.tex`, corrected ARCH 1.0 documents and ACCE configuration/checkpoints in the supplied theory bundle.

The source release is a separate ARCH 1.0 codebase with its own tokenizer, model topology, five-view input description and ACCE-C/ACCE-D variants. It is not structurally interchangeable with the current ARCH_ULTIME four-view byte model. Copying its checkpoint or block code directly would not constitute a faithful port.

**Disposition:** `ARCH_ULTIME_ACCE` is a documented four-view ACCE-C-EMB adaptation. It takes EMB as base and adds CHAR/ST/HME correction branches; it has no independent META view. Only the ACCE attention parameters were trained for 120 updates (48,286 trainable parameters). On the matched evaluation it was slightly worse in test CE than ARCH baseline and 48.4% slower in median forward latency. It is therefore not the recommended default. The original five-view ACCE model itself is not copied into the deliverables.

## 3. ARCH_ULTIME — supplied model / modèle fourni

**Source references:** `ARCH_ULTIME_PERMANENT/implementation/`, `ARCH_ultimate_model_EN.md`, `ARCH_modele_ultime_FR.md`, original `Arch_1_0.tex` and `Arch_2_0.tex`, corrected variants and HLCTC documents.

The inspected implementation has a compact byte-level model with four input views CHAR/ST/EMB/HME, two ARCH blocks, Super-Cord/CordeDLia-weighted local top-k Attention-Revers, an uncertainty/ambiguity-triggered exact causal fallback, causal CRC, LoRA branches, ARCH_N orchestration, a local allowlist/replay/hash-chain NUCLEUS6 demonstration, and a TT-SVD/MPS utility. Its selected checkpoints and training reports are retained in `ARCH_ULTIME/`.

**Fidelity result:** implementation is partial relative to the full theory. Key-gating, HLCTC_s subspace pruning, TSN-controlled variable beam-gating, multi-path attention, persistent/inter-layer K/V cache reuse, and the full six-module NUCLEUS-6 supervision are missing or incomplete. Some concepts are causally used (causal HME, top-k attention, exact fallback, CRC, CordeDLia scoring), but they do not imply the absent mechanisms. No claim of “no missing mechanisms” is made.

## 4. NUCLEUS-6 — cross-cutting security architecture / architecture de sécurité transversale

The theory materials describe six roles: TSN-Core, Mobile Sandbox, Phase-0, COF, ADN_emb_com auditor and HLCTC immunity policy. In the supplied ARCH implementation, the class called `NUCLEUS6` is much narrower: local principal allowlist, duplicate request-ID checks and a SHA-256 chained log. It does not realize the full six-module architecture.

The new PairGuard_arch_v_0 package has research-level local realizations for the six named roles (including logical quarantine, local signature quorum, COF state/lease/CAS/reference counts and manifest auditing). Those are software-local demonstrations, not distributed consensus, an OS sandbox, enterprise PKI/HSM or production threat mitigation.

## 5. Transformer baseline — comparator / modèle de comparaison

The supplied ARCH project included a compact causal Transformer baseline of comparable parameter scale. It was trained/evaluated on the same byte corpus and context protocol. It is substantially faster in forward latency but worse in internal byte-level test CE than the pretraining-only ARCH checkpoint. These small internal results do not generalize to modern pretrained LLMs or large external corpora.

## 6. Backup candidate / candidat de sauvegarde

The backup archive lists five nested packages. The first four were extracted and verified in the previous phase. The fifth release-candidate payload was truncated when first extracted. During resumption, the current RAR was found to be a strict prefix of the original byte stream preserved in the initial snapshot; the complete RAR container was restored to the workspace. A RAR5 decompressor was not available in the resumption runtime, so the fifth payload has not been re-extracted in this phase. See `ARCH_ULTIME/docs/INCIDENT_REPORT_BACKUP_ARCHIVE_FR_EN.md`.

## 7. Overall engineering decision / décision technique globale

- Ship PairGuard_arch_v_0 separately.
- Ship ARCH_ULTIME as the audited base research model with code, checkpoints, formalization and metrics.
- Ship ARCH_ULTIME_ACCE separately as an optional, currently non-superior experimental adaptation.
- Do not claim full theoretical fidelity or production quality until every missing mechanism has a causal implementation, tests, ablations, adequate training and held-out evaluations.
- The raw theory documents and source-derived text datasets remain excluded from the release; names and subject descriptions are supplied instead.

---

## Résumé en français

### PairGuard 2.0.1
Le PairGuard fourni est un système local fondé sur des observations et des preuves. Il conserve explicitement les états observé, partiel, inconnu, indisponible, erreur, ignoré et expurgé. Ses théories portent sur les empreintes multi-facettes, l'équivalence observationnelle, l'identifiabilité, les trajectoires et la séparabilité des sondes. Il ne se connecte pas indépendamment à WhatsApp/Meta, aux messages, appareils, contacts, QR ou OTP. `PairGuard_arch_v_0` est une nouvelle implémentation séparée ; il n'est pas un renommage du ZIP fourni. 18 tests réussissent ; aucune validation terrain ou certification de production n'est revendiquée.

### ARCH 1.0 et ACCE
La livraison fournie ARCH 1.0 possède son propre tokenizer, une topologie différente, une description à cinq vues et des variantes ACCE-C/ACCE-D. Elle n'est pas interchangeable avec le modèle ARCH_ULTIME à quatre vues. `ARCH_ULTIME_ACCE` est une adaptation à quatre vues ACCE-C-EMB, avec EMB comme base et corrections CHAR/ST/HME ; elle ne possède pas de vue META indépendante. 120 mises à jour ont entraîné 48 286 paramètres d'attention. L'évaluation appariée montre une CE test légèrement moins bonne que la baseline ARCH et une latence médiane forward supérieure de 48,4 %. Elle reste expérimentale et n'est pas activée par défaut.

### ARCH_ULTIME
L'implémentation inspectée utilise quatre vues CHAR/ST/EMB/HME, deux blocs ARCH, CordeDLia/Super-Cord, attention locale top-k avec fallback causal exact en cas d'incertitude, CRC causal, LoRA, orchestration ARCH_N, contrôle NUCLEUS6 local par allowlist/anti-rejeu/chaîne SHA-256, et utilitaire mémoire TT-SVD/MPS. La fidélité à la théorie complète est **partielle** : key-gating, pruning HLCTC_s, beam-gating variable piloté par TSN, attention multi-chemins, cache K/V persistant/inter-couches et supervision NUCLEUS-6 complète sont absents ou incomplets. Le paquet ne prétend donc pas qu'aucun mécanisme ne manque.

### NUCLEUS-6
La théorie décrit TSN-Core, Mobile Sandbox, Phase-0, COF, auditeur ADN_emb_com et politique immunitaire HLCTC. Le `NUCLEUS6` de l'ARCH fourni est bien plus limité. PairGuard_arch_v_0 en propose des rôles locaux de niveau recherche, mais pas un consensus distribué, un sandbox système, une PKI/HSM d'entreprise ni une sécurité de production.

### Transformer et sauvegarde
Le Transformer compact est un comparateur de petite échelle, pas un LLM pré-entraîné moderne. Il est plus rapide en forward, alors que le checkpoint ARCH pré-entraîné a une CE test interne plus faible. Le backup liste cinq paquets ; les quatre premiers ont été vérifiés. Le cinquième a été tronqué lors de la première extraction. Le RAR complet a ensuite été restauré depuis le snapshot initial ; faute de décompresseur RAR5 disponible dans l'environnement de reprise, son cinquième payload n'a pas été ré-extrait à cette étape.
