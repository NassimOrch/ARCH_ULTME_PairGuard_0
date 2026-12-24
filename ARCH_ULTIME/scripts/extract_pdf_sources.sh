#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/data/pdf_text"
mkdir -p "$OUT"
for item in \
  "Arch_1_0_corrige_FR.pdf:arch_1_fr.txt" \
  "Arch_2_0_corrige_FR.pdf:arch_2_fr.txt" \
  "originaux/all hl_modifier.pdf:all_hl_modifier.txt"; do
  src="${item%%:*}"; dst="${item#*:}"
  pdftotext -layout "$ROOT/../sources/extracted/$src" "$OUT/$dst"
done
python - "$OUT" <<'PY'
import hashlib, json, pathlib, sys
p=pathlib.Path(sys.argv[1]); rows=[]
for f in sorted(p.glob('*.txt')):
    raw=f.read_bytes(); rows.append({'file':f.name,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'characters':len(raw.decode('utf-8',errors='replace'))})
(p/'extraction_manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
PY
