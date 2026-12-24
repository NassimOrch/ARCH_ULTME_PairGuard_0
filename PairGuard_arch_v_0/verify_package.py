#!/usr/bin/env python3
"""Verify every path listed in SHA256SUMS.txt against its SHA-256 digest."""
from __future__ import annotations
import hashlib, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/"SHA256SUMS.txt"

def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def main()->int:
    if not MANIFEST.is_file():
        print(f"ERROR: missing {MANIFEST}",file=sys.stderr);return 2
    errors=[];checked=0
    for line_no,line in enumerate(MANIFEST.read_text(encoding="utf-8").splitlines(),1):
        if not line.strip():continue
        try: expected,rel=line.split("  ",1)
        except ValueError:
            errors.append(f"line {line_no}: invalid syntax");continue
        p=(ROOT/rel).resolve()
        if ROOT.resolve() not in p.parents:
            errors.append(f"line {line_no}: path escapes package: {rel}");continue
        if not p.is_file():
            errors.append(f"missing: {rel}");continue
        actual=sha256(p);checked+=1
        if actual!=expected:errors.append(f"hash mismatch: {rel}")
    if errors:
        print("PACKAGE VERIFICATION FAILED")
        print("\n".join(errors))
        return 1
    print(f"PACKAGE VERIFIED: {checked} files match SHA-256.")
    return 0
if __name__=="__main__":
    raise SystemExit(main())
