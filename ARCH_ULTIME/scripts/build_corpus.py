#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, re, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    ("corrected_arch_1_fr", ROOT.parent / "sources/extracted/Arch_1_0_corrige_FR.tex"),
    ("corrected_arch_2_fr", ROOT.parent / "sources/extracted/Arch_2_0_corrige_FR.tex"),
    ("corrected_hl_modifier_fr", ROOT.parent / "sources/extracted/all_hl_modifier_corrige_FR.md"),
    ("ultimate_proposal_fr", ROOT.parent / "sources/extracted/ARCH_modele_ultime_FR.md"),
    ("original_arch_1_fr", ROOT.parent / "sources/extracted/originaux/Arch_1_0.tex"),
    ("original_arch_2_fr", ROOT.parent / "sources/extracted/originaux/Arch_2_0.tex"),
]
HEADING = re.compile(r"(?m)^\s*(?:\\(?:chapter|section|subsection|subsubsection)\*?\s*\{([^}]*)\}|#{1,6}\s+(.+?))\s*$")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    return re.sub(r"\s+", " ", s).strip()


def split_sections(text: str):
    matches = list(HEADING.finditer(text))
    if not matches:
        return [("document", text)]
    out = []
    prefix = text[:matches[0].start()].strip()
    if len(prefix) > 100:
        out.append(("preamble", prefix))
    for i, m in enumerate(matches):
        title = (m.group(1) or m.group(2) or f"section-{i}").strip()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        if body:
            out.append((title, title + "\n" + body))
    return out


def chunks(s: str, max_chars: int = 900):
    paras = [p.strip() for p in re.split(r"\n\s*\n", s) if p.strip()]
    buf = ""
    for p in paras:
        if len(p) > max_chars:
            if buf:
                yield buf; buf = ""
            for j in range(0, len(p), max_chars):
                part = p[j:j + max_chars].strip()
                if part:
                    yield part
        elif not buf:
            buf = p
        elif len(buf) + len(p) + 2 <= max_chars:
            buf += "\n\n" + p
        else:
            yield buf; buf = p
    if buf:
        yield buf


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chars", type=int, default=900)
    args = ap.parse_args()
    outdir = ROOT / "data"
    outdir.mkdir(parents=True, exist_ok=True)
    all_rows, missing = [], []
    seen = set()
    for source_id, path in SOURCES:
        if not path.exists():
            missing.append(str(path)); continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        # Remove TeX comment-only lines, retaining equations and commands as source material.
        if path.suffix == ".tex":
            raw = re.sub(r"(?m)^\s*%.*$", "", raw)
        for section_idx, (heading, body) in enumerate(split_sections(raw)):
            for chunk_idx, chunk in enumerate(chunks(body, args.max_chars)):
                normalized = norm(chunk)
                if len(normalized) < 100:
                    continue
                digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                group = f"{source_id}|{norm(heading)}"
                bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
                split = "train" if bucket < 80 else ("validation" if bucket < 90 else "test")
                all_rows.append({"text": chunk, "source_id": source_id, "source_path": str(path.relative_to(ROOT.parent)),
                                 "section": heading, "section_index": section_idx, "chunk_index": chunk_idx,
                                 "text_sha256": digest, "split": split})
    if missing:
        raise FileNotFoundError("Sources manquantes:\n" + "\n".join(missing))
    by_split = {name: [r for r in all_rows if r["split"] == name] for name in ("train", "validation", "test")}
    for name, rows in by_split.items():
        if not rows:
            raise RuntimeError(f"split vide: {name}")
        write_jsonl(outdir / f"{name}.jsonl", rows)
    source_hashes = {}
    for source_id, path in SOURCES:
        source_hashes[source_id] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "corpus_version": "arch-ultime-fr-sections-v1",
        "seed": 20261222,
        "split_policy": "section-group hash modulo 100: train <80, validation <90, test otherwise",
        "deduplication": "exact normalized chunk SHA-256; first canonical source retained",
        "max_chars_per_chunk": args.max_chars,
        "sources": source_hashes,
        "rows": {k: len(v) for k, v in by_split.items()},
        "unique_chunks": len(all_rows),
        "source_ids": sorted({r["source_id"] for r in all_rows}),
        "limitations": ["holdout interne par sections, pas un benchmark indépendant externe",
                        "les sources corrigées et originales peuvent partager des idées; aucun test OOD externe fourni"],
    }
    (outdir / "corpus_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
