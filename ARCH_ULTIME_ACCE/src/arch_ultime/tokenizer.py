from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


class ByteTokenizer:
    """Lossless UTF-8 byte tokenizer with three explicit control tokens."""
    PAD = 256
    BOS = 257
    EOS = 258
    VOCAB_SIZE = 259

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = list(text.encode("utf-8", errors="strict"))
        if add_bos:
            ids.insert(0, self.BOS)
        if add_eos:
            ids.append(self.EOS)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        raw = bytearray()
        for value in ids:
            value = int(value)
            if value < 0 or value >= self.VOCAB_SIZE:
                raise ValueError(f"token id hors vocabulaire: {value}")
            if value < 256:
                raw.append(value)
            elif not skip_special:
                raw.extend({self.PAD: b"<PAD>", self.BOS: b"<BOS>", self.EOS: b"<EOS>"}[value])
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        data = {"kind": "utf8-byte", "vocab_size": self.VOCAB_SIZE,
                "pad_id": self.PAD, "bos_id": self.BOS, "eos_id": self.EOS,
                "lossless_for_utf8": True}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("kind") != "utf8-byte" or data.get("vocab_size") != cls.VOCAB_SIZE:
            raise ValueError("tokenizer incompatible")
        return cls()
