"""Embedding providers and read-only hybrid concept retrieval."""

from collections.abc import Callable, Sequence
import json
import math
import re
import sqlite3
from typing import Protocol
from urllib.request import Request

from .http_utils import open_http


class Embedder(Protocol):
    def embed(self, text: str) -> list[float] | None: ...


class NullEmbedder:
    def embed(self, text: str) -> None:
        return None


def _post_json(url: str, payload: dict, headers: dict[str, str], timeout: float) -> dict:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
    )
    with open_http(request, timeout=timeout) as response:
        return json.load(response)


class OpenAICompatibleEmbedder:
    provider = "openai-compatible"

    def __init__(
        self, base_url: str, model: str, *, api_key: str | None = None, timeout: float = 30,
    ):
        self.url = base_url.rstrip("/") + "/embeddings"
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        response = _post_json(
            self.url, {"model": self.model, "input": text}, self.headers, self.timeout
        )
        return response["data"][0]["embedding"]


class OllamaEmbedder:
    provider = "ollama"

    def __init__(
        self, model: str = "nomic-embed-text", *, base_url: str = "http://127.0.0.1:11434",
        timeout: float = 30,
    ):
        self.url = base_url.rstrip("/") + "/api/embeddings"
        self.model = model
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        response = _post_json(self.url, {"model": self.model, "prompt": text}, {}, self.timeout)
        return response["embedding"]


def embedding_identity(embed_fn: Callable | None) -> str | None:
    """Identify the vector space of a built-in embedding callable."""
    embedder = getattr(embed_fn, "__self__", None)
    if isinstance(embedder, (OpenAICompatibleEmbedder, OllamaEmbedder)):
        return json.dumps([embedder.provider, embedder.model], separators=(",", ":"))
    return None


def _unit_vector(vector: object) -> tuple[float, ...]:
    if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes, bytearray)):
        return ()
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in vector):
        return ()
    try:
        scale = max((abs(float(value)) for value in vector), default=0.0)
        if not scale or not math.isfinite(scale):
            return ()
        scaled = tuple(float(value) / scale for value in vector)
        norm = math.hypot(*scaled)
        return tuple(value / norm for value in scaled) if math.isfinite(norm) else ()
    except OverflowError:
        return ()


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return max(-1.0, min(1.0, math.fsum(x * y for x, y in zip(left, right, strict=True))))


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return zero for empty, incompatible, or unusable vectors."""
    left_unit, right_unit = _unit_vector(left), _unit_vector(right)
    return _dot(left_unit, right_unit) if left_unit and len(left_unit) == len(right_unit) else 0.0


cosine = cosine_similarity


def _stored_vector(value: str | bytes | None) -> tuple[float, ...]:
    if value is None:
        return ()
    try:
        return _unit_vector(json.loads(value))
    except (ValueError, TypeError, RecursionError):
        return ()


def hybrid_match_concepts(
    conn: sqlite3.Connection, query_text: str, *,
    embed_fn: Callable[[str], Sequence[float] | None] | None = None, top_k: int = 20,
) -> list[dict]:
    """Rank concepts by lexical evidence and, when available, cosine similarity."""
    if top_k <= 0 or not query_text.strip():
        return []
    query_vector = _unit_vector(embed_fn(query_text)) if embed_fn is not None else ()
    tokens = dict.fromkeys(re.findall(r"[^\W_]+", query_text.lower()))
    match = " OR ".join(f'"{token}"' for token in tokens)
    lexical = {}
    lexical_results = []
    if match:
        rows = conn.execute(
            """
            SELECT concepts.concept_id, concepts.title, concepts.core_idea, concepts.body,
                   bm25(concepts_fts) AS bm25_score
            FROM concepts_fts JOIN concepts USING (concept_id)
            WHERE concepts_fts MATCH ?
            ORDER BY bm25_score, concepts.concept_id
            LIMIT ?
            """,
            (match, -1 if query_vector else top_k),
        )
        for index, (concept_id, title, core_idea, body, bm25) in enumerate(rows):
            lexical_score = 1 / (1 + 0.25 * index)
            lexical[concept_id] = (lexical_score, bm25)
            if index < top_k:
                lexical_results.append({
                    "concept_id": concept_id, "title": title, "core_idea": core_idea, "body": body,
                    "score": lexical_score, "lexical_score": lexical_score,
                    "cosine_score": None, "bm25": bm25,
                })

    if query_vector:
        fields = ("concept_id", "title", "core_idea", "body", "embedding_json")
        candidates = conn.execute(
            f"SELECT {', '.join(fields)}, embedding_identity FROM concepts"
        ).fetchall()
        identity = embedding_identity(embed_fn)
        vectors = [_stored_vector(row[4]) if row[5] == identity else () for row in candidates]
        if any(len(vector) == len(query_vector) for vector in vectors):
            results = []
            for row, vector in zip(candidates, vectors, strict=True):
                concept = dict(zip(fields[:4], row[:4], strict=True))
                lexical_score, bm25 = lexical.get(concept["concept_id"], (0.0, None))
                similarity = _dot(query_vector, vector) if len(vector) == len(query_vector) else 0.0
                concept.update(
                    score=0.72 * max(0.0, similarity) + 0.28 * lexical_score,
                    lexical_score=lexical_score,
                    cosine_score=similarity,
                    bm25=bm25,
                )
                results.append(concept)
            results.sort(key=lambda row: (-row["score"], -row["lexical_score"], row["concept_id"]))
            return results[:top_k]

    return lexical_results
