"""TF-IDF retrieval with optional all-MiniLM-L6-v2 hybrid scoring."""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .cache import MemoryCache, stable_hash
from .config import SETTINGS

logger = logging.getLogger(__name__)
_RETRIEVAL_CACHE = MemoryCache(max_items=SETTINGS.cache_max_items, ttl_seconds=SETTINGS.cache_ttl_seconds)


def _minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    low, high = float(np.min(values)), float(np.max(values))
    if high - low < 1e-12:
        return np.ones_like(values) if high > 0 else np.zeros_like(values)
    return (values - low) / (high - low)


@lru_cache(maxsize=2)
def _load_embedding_model(model_name: str):
    from sentence_transformers import SentenceTransformer
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def _embedding_scores(query: str, texts: list[str], model_name: str) -> np.ndarray:
    """Encode the corpus once and reuse corpus/query vectors across claims."""
    model = _load_embedding_model(model_name)
    corpus_key = stable_hash("corpus-vectors", model_name, *texts)
    query_key = stable_hash("query-vector", model_name, query)
    corpus_vectors = _RETRIEVAL_CACHE.get(corpus_key)
    if corpus_vectors is None:
        corpus_vectors = model.encode(
            texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False,
        )
        corpus_vectors = np.asarray(corpus_vectors, dtype=np.float32)
        _RETRIEVAL_CACHE.set(corpus_key, corpus_vectors)
    else:
        corpus_vectors = np.asarray(corpus_vectors, dtype=np.float32)

    query_vector = _RETRIEVAL_CACHE.get(query_key)
    if query_vector is None:
        query_vector = model.encode([query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        query_vector = np.asarray(query_vector[0], dtype=np.float32)
        _RETRIEVAL_CACHE.set(query_key, query_vector)
    else:
        query_vector = np.asarray(query_vector, dtype=np.float32)
    return np.asarray(corpus_vectors @ query_vector, dtype=float)


def _tfidf_scores(query: str, texts: list[str]) -> np.ndarray:
    """Fit/cache the TF-IDF matrix once per corpus and score queries rapidly."""
    index_key = stable_hash("tfidf-index-v1", *texts)
    cached_index = _RETRIEVAL_CACHE.get(index_key)
    if cached_index is None:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        try:
            matrix = vectorizer.fit_transform(texts)
        except ValueError:  # e.g. text contains only stop words or punctuation
            _RETRIEVAL_CACHE.set(index_key, (None, None))
            return np.zeros(len(texts), dtype=float)
        cached_index = (vectorizer, matrix)
        _RETRIEVAL_CACHE.set(index_key, cached_index)
    else:
        vectorizer, matrix = cached_index
    if vectorizer is None or matrix is None:
        return np.zeros(len(texts), dtype=float)
    query_vector = vectorizer.transform([query])
    return cosine_similarity(query_vector, matrix).ravel()


def retrieve_with_meta(query: str, chunks: Iterable[dict], top_k: int = None,
                       use_embeddings: bool | None = None,
                       method: str | None = None,
                       min_threshold: float = 0.0) -> list[dict]:
    """Return top passages with combined score and original provenance.

    Embeddings are opt-in (ENABLE_EMBEDDINGS=true or method in ('hybrid', 'dense')).
    Supported methods: 'tfidf' (lexical), 'dense' (MiniLM), 'hybrid'.
    """
    query = (query or "").strip()
    rows = [c for c in (chunks or []) if (c.get("text") or "").strip()]
    if not query or not rows:
        return []
    top_k = max(1, int(top_k or SETTINGS.retrieval_default_k))
    texts = [row["text"] for row in rows]

    norm_method = (method or "").strip().lower()
    if norm_method in ("dense", "embeddings"):
        need_tfidf = False
        need_embeddings = True
    elif norm_method in ("tfidf", "lexical", "bm25"):
        need_tfidf = True
        need_embeddings = False
    elif norm_method == "hybrid":
        need_tfidf = True
        need_embeddings = True
    else:
        need_tfidf = True
        need_embeddings = SETTINGS.enable_embeddings if use_embeddings is None else bool(use_embeddings)

    tfidf_raw = np.zeros(len(rows), dtype=float)
    tfidf_norm = np.zeros(len(rows), dtype=float)
    if need_tfidf:
        tfidf_raw = _tfidf_scores(query, texts)
        tfidf_norm = _minmax(tfidf_raw)

    embedding_raw = np.zeros(len(rows), dtype=float)
    embedding_norm = np.zeros(len(rows), dtype=float)
    embeddings_used = False
    SEMANTIC_NOISE_FLOOR = 0.28
    if need_embeddings:
        try:
            embedding_raw = _embedding_scores(query, texts, SETTINGS.embedding_model)
            embeddings_used = True
        except Exception as exc:
            logger.warning("Embedding retrieval unavailable; falling back to TF-IDF: %s", exc)
        if embeddings_used:
            max_raw_emb = float(np.max(embedding_raw)) if embedding_raw.size > 0 else 0.0
            if max_raw_emb < SEMANTIC_NOISE_FLOOR:
                # Query has no semantic relevance to any chunk in the document (pure noise)
                embedding_norm = np.zeros(len(rows), dtype=float)
            else:
                # Zero out noise below the floor and normalize genuine semantic matches
                clipped_emb = np.where(embedding_raw >= SEMANTIC_NOISE_FLOOR, embedding_raw, 0.0)
                embedding_norm = _minmax(clipped_emb)


    if embeddings_used and need_tfidf:
        total_weight = SETTINGS.tfidf_weight + SETTINGS.embedding_weight
        combined = (
            SETTINGS.tfidf_weight * tfidf_norm + SETTINGS.embedding_weight * embedding_norm
        ) / total_weight
        retrieval_method = "hybrid_tfidf_embeddings"
    elif embeddings_used and not need_tfidf:
        combined = embedding_norm
        retrieval_method = "dense_embeddings"
    else:
        combined = tfidf_norm
        retrieval_method = "tfidf"

    # Filter by minimum threshold if configured
    if min_threshold > 0.0:
        valid_indices = np.where(combined >= min_threshold)[0]
        if len(valid_indices) == 0:
            # If all filtered out, keep at least the single best match as fallback
            valid_indices = np.array([int(np.argmax(combined))])
    else:
        valid_indices = np.arange(len(rows))

    sub_combined = combined[valid_indices]
    order = valid_indices[np.argsort(-sub_combined, kind="stable")[:top_k]]
    results = []
    for rank, idx in enumerate(order, start=1):
        item = dict(rows[int(idx)])
        item.update({
            "score": float(combined[idx]),
            "tfidf_score": float(tfidf_raw[idx]),
            "tfidf_normalized": float(tfidf_norm[idx]),
            "embedding_score": float(embedding_raw[idx]) if embeddings_used else None,
            "embedding_normalized": float(embedding_norm[idx]) if embeddings_used else None,
            "retrieval_method": retrieval_method,
            "rank": rank,
        })
        results.append(item)
    return results



def retrieve(query: str, chunks: Iterable[dict], top_k: int = None) -> list[str]:
    """Convenience function returning passage text only."""
    return [item["text"] for item in retrieve_with_meta(query, chunks, top_k=top_k)]


def clear_retrieval_cache() -> None:
    _RETRIEVAL_CACHE.clear()
