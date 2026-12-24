# PairGuard_arch_v_0

**Version : 0.1.0 — prototype local de recherche et d'aide à la revue**

PairGuard_arch_v_0 est un moteur local, déterministe et fondé sur des preuves typées. Il aide à structurer des observations humaines, à préserver l'inconnu, à comparer des empreintes multi-facettes et à orchestrer une revue hiérarchique inspirée de NUCLEUS‑6.

## Ce que le projet fait

- Valide des observations humaines avec des contrats de données stricts.
- Conserve les états `OBSERVED`, `PARTIAL`, `UNKNOWN`, `UNAVAILABLE`, `ERROR`, `SKIPPED` et `REDACTED` sans transformer une absence d'information en preuve négative.
- Construit des empreintes séparant inventaire, interaction, compte, contexte et provenance.
- Déclare l'identifiabilité ou la non-identifiabilité d'une propriété à travers les hypothèses compatibles.
- Classe les sondes manuelles autorisées par une règle minimax déterministe, sans les exécuter.
- Enregistre des événements dans un ledger local chaîné SHA‑256 et signé Ed25519, avec anti-rejeu, verrou d'écriture et checkpoints à stocker hors du workspace.
- Implémente les six rôles NUCLEUS‑6 à un niveau local expérimental : TSN-Core, quarantaine logique Mobile Sandbox, vérification Phase‑0 par quorum de clés de confiance, COF avec bail/CAS/refcount, auditeur de manifeste ADN_emb_com, et politique HLCTC.

## Ce que le projet ne fait pas

Il ne se connecte pas à WhatsApp/Meta ou à Internet, ne lit pas de messages ni de contacts, ne scanne pas de QR, ne collecte pas de codes OTP, n'accède pas à un compte et ne contrôle pas un appareil. Il ne peut donc pas confirmer indépendamment un piratage réel, bloquer un lien ou certifier qu'un compte est sécurisé. La signature atteste l'intégrité locale après saisie ; elle ne prouve pas la véracité d'une observation manuelle.

`NO_ANOMALY_OBSERVED` n'est **pas** une garantie de sécurité.

## Installation

Python 3.10 ou plus récent est requis.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pip install pytest
```

Dépendance cryptographique : `cryptography` (Ed25519).

## Utilisation de bout en bout

### 1. Initialiser un workspace local

```bash
pairguard-arch init ./workspace_pg
```

Le workspace contient une paire de clés Ed25519 locale, un sel de pseudonymisation, `workspace.json` et `evidence/ledger.jsonl`. Protégez la clé privée ; ne la publiez jamais. La clé locale n'est pas une PKI d'entreprise.

### 2. Préparer un événement manuel

Créez `observation.json` avec un schéma de ce type (horodatages ISO 8601 avec fuseau) :

```json
{
  "event_id": "event_0001",
  "session_id": "session_001",
  "sequence": 1,
  "account_ref": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "probe_id": "devices.linked_inventory",
  "status": "UNKNOWN",
  "value": null,
  "uncertainty": "UNKNOWN",
  "observed_at": "2026-12-24T10:00:00+01:00",
  "captured_at": "2026-12-24T10:00:00+01:00",
  "source": "OWNER",
  "context": {"platform": "android"}
}
```

N'inscrivez aucun numéro de téléphone, mot de passe, QR, OTP, code d'appairage, jeton ou contenu de message. `account_ref` doit être un pseudonyme hexadécimal de 32 caractères généré hors du présent exemple ; la valeur d'exemple est fictive.

### 3. Ajouter l'observation et vérifier le ledger

```bash
pairguard-arch observe ./workspace_pg ./observation.json
pairguard-arch verify ./workspace_pg
pairguard-arch assess ./workspace_pg
```

Le même `event_id` ne peut être ajouté deux fois. Les modifications postérieures sont détectées lors de la vérification.

### 4. Créer un checkpoint hors du workspace

Depuis Python :

```python
from pairguard_arch_v0.ledger import create_checkpoint, verify_checkpoint

create_checkpoint("./workspace_pg", "/chemin/externe/checkpoint.json")
print(verify_checkpoint("./workspace_pg", "/chemin/externe/checkpoint.json"))
```

Stockez le checkpoint sur un support distinct, idéalement hors ligne. Un checkpoint remplacé avec le workspace ne protège pas contre une compromission coordonnée.

### 5. Exécuter les tests

```bash
pytest -q
```

## Modules NUCLEUS‑6 : portée réelle en v0

- **TSN-Core :** score pondéré 0.60/0.25/0.15 et seuils de triage, pas une probabilité.
- **Mobile Sandbox :** quarantaine logique dans le programme, pas un sandbox système.
- **Phase‑0 :** vérification locale de signatures et de quorum de clés distinctes ; pas de consensus distribué ni réseau.
- **COF :** cycle d'état avec bail, génération CAS et compteur de références.
- **ADN_emb_com Auditor :** contrôle hash/manifeste/projections/poids ; pas de preuve de qualité sémantique ou de reconstruction tensorielle.
- **HLCTC :** sélection d'une action de revue ; pas de révocation PKI ni suppression automatique.

## Contenu du paquet

- `src/pairguard_arch_v0/` : code Python complet du prototype.
- `tests/` : tests unitaires et tests d'intégrité.
- `docs/FORMALIZATION_FR.md` et `docs/FORMALIZATION_EN.md` : formalisation bilingue.
- `SOURCE_INVENTORY/` : catalogue des sources fournies, noms, tailles et empreintes ; les sources originales ne sont pas recopiées dans ce livrable.
- `LICENSE.txt` et `LICENSE_FR.txt` : licence personnalisée demandée.

## Statut scientifique et sécurité

Il s'agit d'un prototype local de recherche, sans étude terrain, sans audit indépendant, sans test de faux positifs/négatifs et sans PKI/HSM d'entreprise. Les poids TSN doivent être validés sur données autorisées avant tout usage opérationnel. Les clés de confiance Phase‑0 doivent être enrôlées indépendamment. Ce paquet n'est ni un service de surveillance ni une preuve judiciaire.

## Licence et confidentialité du projet

Les conditions demandées figurent dans `LICENSE.txt` et `LICENSE_FR.txt` : une licence sans redevance peut être envisagée uniquement tant que le chiffre d'affaires total de l'entreprise, toutes sources de revenus confondues, ne dépasse pas 1 000 000 USD ; **tout usage commercial exige malgré tout un accord écrit préalable signé par Bensalem Nassim**. L'accord signé doit préciser le périmètre de l'entreprise et la période de mesure des revenus. Il s'agit d'un modèle de licence personnalisé non standard OSI, et non d'un avis juridique ; aucune signature de l'auteur n'est prétendue dans ce paquet.

Ce paquet ne publie ni les documents sources originaux ni le modèle complet. Le modèle complet est réservé aux Releases publiées par l'auteur, au moment et à l'endroit qu'il choisira. Aucune publication publique ni aucun téléversement externe n'ont été effectués dans le cadre de ce travail.
