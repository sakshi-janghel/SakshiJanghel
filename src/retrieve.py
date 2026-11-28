"""Offline BM25 retrieval over approved support articles with stable source IDs."""
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

TOKEN_RE = re.compile(r"[a-z0-9_]+", re.I)


def tokens(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "") if len(t) > 1]


def load_documents(path: str | Path) -> list[dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("documentation corpus must be a JSON array")
    docs = []
    seen_doc_ids: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"documentation entry at index {index} must be an object")
        doc_id = item.get("doc_id") or item.get("id")
        content = item.get("content")
        if (
            not isinstance(doc_id, str)
            or not doc_id.strip()
            or not isinstance(content, str)
            or not content.strip()
        ):
            raise ValueError(
                f"documentation entry at index {index} must have a non-empty ID and content"
            )
        if doc_id in seen_doc_ids:
            raise ValueError(f"duplicate documentation ID: {doc_id}")
        seen_doc_ids.add(doc_id)
        docs.append({"doc_id": doc_id, "title": str(item.get("title", "")),
                     "category": str(item.get("category", "")), "content": content,
                     "last_reviewed_days_ago": item.get("last_reviewed_days_ago")})
    return docs


def _chunks(doc: dict[str, Any], max_chars: int = 1000) -> list[dict[str, Any]]:
    text = doc.get("content") or ""
    sections = [section.strip() for section in re.split(r"(?m)(?=^#{1,6}\s+)", text) if section.strip()]
    groups: list[str] = []
    for section in sections:
        if len(section) <= max_chars:
            groups.append(section)
            continue
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section) if p.strip()]
        heading = paragraphs[0] if paragraphs and re.match(r"^#{1,6}\s+", paragraphs[0]) else ""
        current = ""
        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if current and len(candidate) > max_chars and current != heading:
                groups.append(current)
                current = f"{heading}\n\n{paragraph}" if heading and paragraph != heading else paragraph
            else:
                current = candidate
        if current:
            groups.append(current)
    if not groups:
        groups = [text.strip()] if text.strip() else [""]
    return [{"doc_id": doc.get("doc_id", ""), "title": doc.get("title", ""),
             "category": doc.get("category", ""), "text": chunk,
             "last_reviewed_days_ago": doc.get("last_reviewed_days_ago")}
            for chunk in groups if chunk.strip()]


def _attach_resolution(
    passage: dict[str, Any],
    resolution_by_doc: dict[str, dict[str, Any]],
    notes_by_doc: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    result = dict(passage)
    for section in (
        resolution_by_doc.get(result["doc_id"]),
        notes_by_doc.get(result["doc_id"]),
    ):
        if section and section["text"] not in result["text"]:
            result["text"] = f"{result['text']}\n\n{section['text']}"
    return result


class PassageRetriever(Protocol):
    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        ...


@lru_cache(maxsize=2)
def _sentence_transformer_embedding_function(model_name: str):
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    return SentenceTransformerEmbeddingFunction(
        model_name=model_name,
        device="cpu",
        normalize_embeddings=True,
    )


class EmbeddingRetriever:
    def __init__(self, documents: list[dict[str, Any]], model_name: str = "all-MiniLM-L6-v2",
                 embedding_function: Any | None = None):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.passages = [chunk for doc in documents for chunk in _chunks(doc)]
        if not self.passages:
            self.collection = None
            return

        self._client = chromadb.EphemeralClient(
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self._client.create_collection(
            name="cloudserve-support",
            metadata={"hnsw:space": "cosine"},
            embedding_function=embedding_function or _sentence_transformer_embedding_function(model_name),
        )
        self._passages_by_id = {
            f"passage-{index}": passage for index, passage in enumerate(self.passages)
        }
        self._resolution_by_doc = {
            passage["doc_id"]: passage for passage in self.passages
            if re.search(r"(?:^|\s)##\s+Resolution\b", passage["text"], re.I)
        }
        self._notes_by_doc = {
            passage["doc_id"]: passage for passage in self.passages
            if re.search(r"(?:^|\s)##\s+Notes\b", passage["text"], re.I)
        }
        self.collection.add(
            ids=list(self._passages_by_id),
            documents=[
                f"{passage['title']}\n\n{passage['text']}"
                for passage in self._passages_by_id.values()
            ],
        )

    @classmethod
    def from_file(cls, path: str | Path, model_name: str = "all-MiniLM-L6-v2") -> "EmbeddingRetriever":
        return cls(load_documents(path), model_name=model_name)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if self.collection is None or not query.strip():
            return []
        results = self.collection.query(
            query_texts=[query],
            n_results=min(max(1, top_k * 3), len(self.passages)),
            include=["distances"],
        )
        ids = results["ids"][0]
        distances = results["distances"][0]
        found = []
        seen_doc_ids = set()
        for passage_id, distance in zip(ids, distances):
            source = self._passages_by_id[passage_id]
            if source["doc_id"] in seen_doc_ids:
                continue
            seen_doc_ids.add(source["doc_id"])
            passage = _attach_resolution(
                source,
                self._resolution_by_doc,
                self._notes_by_doc,
            )
            passage["score"] = round(max(0.0, min(1.0, 1.0 - float(distance))), 4)
            found.append(passage)
            if len(found) >= top_k:
                break
        return found


class HybridRetriever:
    def __init__(self, documents: list[dict[str, Any]], model_name: str = "all-MiniLM-L6-v2",
                 embedding_function: Any | None = None):
        self.dense = EmbeddingRetriever(
            documents,
            model_name=model_name,
            embedding_function=embedding_function,
        )
        self.lexical = BM25Retriever(documents)
        self.passages = self.dense.passages

    @classmethod
    def from_file(cls, path: str | Path, model_name: str = "all-MiniLM-L6-v2") -> "HybridRetriever":
        return cls(load_documents(path), model_name=model_name)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        candidate_count = max(10, top_k * 3)
        dense_hits = self.dense.search(query, top_k=candidate_count)
        lexical_hits = self.lexical.search(query, top_k=candidate_count)
        candidates: dict[str, dict[str, Any]] = {}
        for score_key, hits in (("dense_score", dense_hits), ("lexical_score", lexical_hits)):
            for passage in hits:
                candidate = candidates.setdefault(passage["doc_id"], {
                    **passage,
                    "score": 0.0,
                    "dense_score": 0.0,
                    "lexical_score": 0.0,
                })
                component_score = float(passage["score"])
                candidate[score_key] = component_score
                candidate["score"] += 0.5 * component_score
                if score_key == "dense_score":
                    candidate["text"] = passage["text"]
        ranked = sorted(
            candidates.values(),
            key=lambda passage: (passage["score"], passage["doc_id"]),
            reverse=True,
        )
        return ranked[:max(1, top_k)]


class BM25Retriever:
    def __init__(self, documents: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.passages = [chunk for doc in documents for chunk in _chunks(doc)]
        self.k1, self.b = k1, b
        self.term_counts = [Counter(tokens(p["title"] + " " + p["text"])) for p in self.passages]
        self.lengths = [sum(c.values()) for c in self.term_counts]
        self.avgdl = sum(self.lengths) / max(1, len(self.lengths))
        self.df = Counter(term for counts in self.term_counts for term in counts.keys())

    @classmethod
    def from_file(cls, path: str | Path) -> "BM25Retriever":
        return cls(load_documents(path))

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        q = set(tokens(query))
        if not q or not self.passages:
            return []
        n = len(self.passages)
        best_by_doc: dict[str, tuple[float, dict[str, Any]]] = {}
        resolution_by_doc = {
            passage["doc_id"]: passage for passage in self.passages
            if re.search(r"(?:^|\s)##\s+Resolution\b", passage["text"], re.I)
        }
        notes_by_doc = {
            passage["doc_id"]: passage for passage in self.passages
            if re.search(r"(?:^|\s)##\s+Notes\b", passage["text"], re.I)
        }
        for i, counts in enumerate(self.term_counts):
            score = 0.0
            dl = self.lengths[i]
            for term in q:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                score += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1)))
            if score > 0:
                passage = dict(self.passages[i])
                current = best_by_doc.get(passage["doc_id"])
                if current is None or score > current[0]:
                    best_by_doc[passage["doc_id"]] = (score, passage)
        found = []
        for doc_id, (raw_score, passage) in best_by_doc.items():
            passage = _attach_resolution(passage, resolution_by_doc, notes_by_doc)
            passage["score"] = round(raw_score / (raw_score + 3.0), 4)
            found.append(passage)
        found.sort(key=lambda p: (p["score"], p["doc_id"]), reverse=True)
        return found[:max(1, top_k)]
