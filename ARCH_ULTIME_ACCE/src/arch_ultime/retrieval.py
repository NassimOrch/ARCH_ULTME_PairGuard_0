"""Source-grounded BM25 retrieval extension (not neural text generation)."""
from __future__ import annotations

import json
import math
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

_TOKEN_RE = re.compile(r"[\wÀ-ÿ]+(?:[-./][\wÀ-ÿ]+)*", re.UNICODE)


def normalized_source_digest(text: str) -> str:
    """SHA-256 used by the corpus manifest: NFKC + casefold + whitespace folding."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [t for t in _TOKEN_RE.findall(normalized) if t and not t.isdigit()]


class GroundedRetriever:
    """Small deterministic BM25 index over traceable source chunks.

    The retriever returns verbatim snippets and provenance. It does not ask the
    neural model to paraphrase and must not be reported as a language-model score.
    """
    def __init__(self, documents: Iterable[dict], k1: float = 1.5, b: float = 0.75):
        self.documents = list(documents)
        if not self.documents:
            raise ValueError("retrieval index is empty")
        self.k1 = float(k1)
        self.b = float(b)
        if self.k1 <= 0 or not 0 <= self.b <= 1:
            raise ValueError("invalid BM25 parameters")
        self.tokens = [tokenize(str(d.get("text", ""))) for d in self.documents]
        self.lengths = [len(x) for x in self.tokens]
        self.avgdl = sum(self.lengths) / max(1, len(self.lengths))
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.df: Counter[str] = Counter()
        for i, toks in enumerate(self.tokens):
            tf = Counter(toks)
            for term, freq in tf.items():
                self.postings[term].append((i, freq))
                self.df[term] += 1

    @classmethod
    def from_jsonl_dir(cls, data_dir: str | Path) -> "GroundedRetriever":
        data_dir = Path(data_dir)
        docs = []
        for split in ("train", "validation", "test"):
            path = data_dir / f"{split}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(path)
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        row["split"] = split
                        docs.append(row)
        return cls(docs)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        qterms = tokenize(query)
        if not qterms:
            return []
        qtf = Counter(qterms)
        n = len(self.documents)
        scores: dict[int, float] = defaultdict(float)
        for term, qcount in qtf.items():
            df = self.df.get(term, 0)
            if not df:
                continue
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for doc_id, freq in self.postings.get(term, ()):
                dl = self.lengths[doc_id]
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self.avgdl))
                scores[doc_id] += idf * (freq * (self.k1 + 1.0) / denom) * min(qcount, 2)
        qnorm = unicodedata.normalize("NFKC", query).casefold().strip()
        ranked = sorted(scores.items(), key=lambda x: (-x[1], self.documents[x[0]].get("text_sha256", "")))
        out = []
        for doc_id, score in ranked[:top_k]:
            row = self.documents[doc_id]
            text = str(row.get("text", ""))
            # A phrase match is a transparent ranking bonus, not text generation.
            if qnorm and qnorm in unicodedata.normalize("NFKC", text).casefold():
                score += 1.0
            out.append({
                "score": float(score),
                "text": text,
                "source_id": row.get("source_id"),
                "source_path": row.get("source_path"),
                "section": row.get("section"),
                "section_index": row.get("section_index"),
                "text_sha256": row.get("text_sha256"),
                "split": row.get("split"),
                "answer_type": "verbatim_source_excerpt",
            })
        return sorted(out, key=lambda x: (-x["score"], x.get("text_sha256") or ""))


def load_default_retriever() -> GroundedRetriever:
    root = Path(__file__).resolve().parents[2]
    return GroundedRetriever.from_jsonl_dir(root / "data")
