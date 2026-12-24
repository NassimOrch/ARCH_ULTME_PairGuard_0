# Incident report — backup archive truncation and recovery / Rapport d'incident — troncature et récupération de l'archive de secours

**Incident ID:** AU-INC-2026-12-24-01  
**Observed during:** resumption audit, 24 December 2026  
**Affected item:** `arch_ultime_backup.rar` at `/mnt/data/arch_ultime_backup.rar`  
**Severity:** integrity discrepancy; recoverable container; one nested payload not re-extracted in this runtime.

## 1. Observed facts / Faits observés

At initial workspace creation, the registry recorded SHA-256:

`97443de75ba4cf495fd196c0804ec067268cb9833c99f9c38f5668ff85c32800`

The initial verified snapshot `snapshot_20261224T092303Z_001_rar_extraction_verified_with_backup_archive_anomaly.tar.gz` contains a byte-for-byte copy of the archive with:
- size: **387,940,352 bytes**
- SHA-256: `97443de75ba4cf495fd196c0804ec067268cb9833c99f9c38f5668ff85c32800`

The archive currently present at the input path during resumption had:
- size: **379,174,912 bytes**
- SHA-256: `71b3274647b73ccad274c31622e9f3bb71d388b3cf75dcc81c3d1fcbb6dd8fe1`

A byte comparison established that the current file is an exact prefix of the snapshot copy. It is missing the final **8,765,440 bytes**. This is an observed truncation, not an inference from file names.

The initial extraction of `05_release_candidate.tar.gz` yielded **237,991,233 bytes**, compared with the RAR index's declared uncompressed size of **294,122,455 bytes**. Its gzip test reports `unexpected end of file`; `tar -tzf` reports `Unexpected EOF`. The first four nested packages were extracted and verified in the previous work phase.

## 2. Recovery / Récupération

The original full RAR byte stream was recovered from the verified initial snapshot to:

`/mnt/data/AU_workspace/metadata/arch_ultime_backup_from_verified_initial_snapshot.rar`

Its size and SHA-256 match the initial registry record exactly. The truncated file was preserved separately at:

`/mnt/data/AU_workspace/metadata/arch_ultime_backup_current_at_resume.rar`

The original input path was not overwritten. The main archive `ARCH_ULTIME_PairGuard.rar` still matches its recorded SHA-256 and the main extraction had already passed its per-entry integrity checks.

The restored RAR index lists the same five nested packages and their declared sizes. However, this runtime does not currently contain a RAR5 decompression executable/library. Therefore the restored fifth payload has **not** been re-extracted and verified in this resumed session. No claim is made that the damaged extracted `05_release_candidate.tar.gz` was repaired. Its partial copy remains preserved.


### Later verification update — third byte sequence observed

During the final delivery check, the same input path contained a third, shorter byte sequence:
- size: **341,491,712 bytes**
- SHA-256: `333e9056179f48913cb879a1edb6b6a3830ce4f543fb4a699b63d5b52e7b3cfb`

A byte-for-byte comparison established that this third file is an exact prefix of the 379,174,912-byte copy preserved during resumption, and therefore also an exact prefix of the recovered 387,940,352-byte original. It is missing **46,448,640 bytes** relative to the recovered original, including **37,683,200 additional bytes** relative to the 379,174,912-byte resumption copy. This third version was preserved separately at:

`/mnt/data/AU_workspace/metadata/arch_ultime_backup_current_at_final_check.rar`

No inference is made about why the input path now contains a shorter prefix. The observation establishes the byte relationship and sizes only; the process or cause remains unknown.

## 3. Cause assessment / Évaluation de la cause

**The proven cause of the discrepancy is truncation of the current RAR file relative to the complete byte stream stored in the initial snapshot. The underlying reason for that truncation is unknown.**

The available evidence does not establish whether the shorter file resulted from an interrupted copy, storage/transfer fault, user-side replacement, system process, permission change, intentional modification, or any other specific cause. No evidence in this workspace proves that access was removed, that the file was manipulated deliberately, or that a person or system acted maliciously. It would be dishonest to assert any such explanation without further forensic evidence.

## 4. Impact / Impact

- The primary user archive and extracted primary source tree remain available and were already verified.
- The complete backup RAR container is recoverable from the initial snapshot and is preserved at the path above.
- The first four backup packages were verified in the earlier phase.
- The fifth extracted package remains truncated; this resumption did not restore its payload because a RAR5 decompressor was unavailable.
- No released model checkpoint or source file in the main extraction has been identified as missing due to this incident.

## 5. Corrective controls / Mesures correctives

1. Keep the full recovered RAR copy and the shorter current copy separate.
2. Preserve their SHA-256 values and sizes in the registry.
3. Do not overwrite either original.
4. Before relying on the fifth package, extract it from the recovered full RAR with a trusted RAR5-capable tool and verify both RAR CRC and inner gzip/tar integrity.
5. Continue to take three independent workspace snapshots and update their registry copies after each significant milestone.

## 6. Attestation / Attestation

This report distinguishes verified measurements from unknown causes. It does not accuse a person or system and does not certify legal authorship. The author named in the project request is Bensalem Nassim; this report is signed by the automated audit executor, not by that author.

**Signed:** ChatGPT automated workspace audit executor  
**Date:** 2026-12-24  
**Report SHA-256:** recorded in the package-level `SHA256SUMS.txt` manifest under `docs/INCIDENT_REPORT_BACKUP_ARCHIVE_FR_EN.md`.


### Mise à jour de la vérification finale — troisième séquence d’octets observée

Lors du contrôle final de livraison, le même chemin d’entrée contenait une troisième séquence d’octets, plus courte :
- taille : **341 491 712 octets**
- SHA-256 : `333e9056179f48913cb879a1edb6b6a3830ce4f543fb4a699b63d5b52e7b3cfb`

Une comparaison octet par octet a établi que ce troisième fichier est un préfixe exact de la copie de 379 174 912 octets préservée lors de la reprise, et donc également un préfixe exact de l’original récupéré de 387 940 352 octets. Il manque **46 448 640 octets** par rapport à l’original récupéré, dont **37 683 200 octets supplémentaires** par rapport à la copie observée lors de la reprise. Cette troisième version a été préservée séparément à l’emplacement :

`/mnt/data/AU_workspace/metadata/arch_ultime_backup_current_at_final_check.rar`

Aucune hypothèse n’est formulée sur la raison pour laquelle le chemin d’entrée contient désormais un préfixe plus court. L’observation établit uniquement la relation binaire et les tailles ; le processus ou la cause restent inconnus.
