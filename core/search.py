"""Hybrid RAG: vector + keyword (BM25-lite) + MMR rerank.

Зачем: чистая векторка плохо ловит точные термины («FVG», «$77k») и
переранжирует похожие чанки в топ. Hybrid даёт лучший recall,
MMR — diversity (не 5 одинаковых абзацев про одно и то же).
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Set, Tuple

from qdrant_client.models import FieldCondition, Filter, MatchValue

from config import settings
from core.rag_memory import _embed, client

logger = logging.getLogger(__name__)


_STOPWORDS = {
    "и", "в", "на", "с", "по", "для", "из", "к", "о", "об", "от",
    "не", "но", "или", "это", "как", "что", "то", "же", "бы", "ли",
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "is", "are",
    "at", "on", "by", "with", "this", "that", "it",
}


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[\w$%.]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def _keyword_score(query_tokens: List[str], doc_text: str) -> float:
    """Простейший BM25-подобный скор: пересечение токенов с IDF-весами."""
    if not query_tokens:
        return 0.0
    doc_tokens = _tokenize(doc_text)
    if not doc_tokens:
        return 0.0
    doc_counter = Counter(doc_tokens)
    q_counter = Counter(query_tokens)
    score = 0.0
    for token, q_count in q_counter.items():
        # tf в документе, штраф за длину
        tf = doc_counter.get(token, 0)
        if tf:
            score += math.log(1 + tf) * q_count
    return score / (1 + math.log(len(doc_tokens) + 1))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _mmr_rerank(
    query_emb: List[float],
    candidates: List[Tuple[dict, List[float], float]],
    lambda_: float,
    k: int,
) -> List[dict]:
    """Maximal Marginal Relevance — балансирует релевантность и разнообразие."""
    if not candidates:
        return []
    selected: List[Tuple[dict, List[float], float]] = []
    pool = list(candidates)
    while pool and len(selected) < k:
        best_idx = 0
        best_score = -float("inf")
        for i, (_, emb, rel) in enumerate(pool):
            if selected:
                max_sim = max(_cosine(emb, s[1]) for s in selected)
            else:
                max_sim = 0.0
            mmr = lambda_ * rel - (1 - lambda_) * max_sim
            if mmr > best_score:
                best_score = mmr
                best_idx = i
        selected.append(pool.pop(best_idx))
    return [s[0] for s in selected]


def hybrid_search(
    collection: str,
    query: str,
    limit: int = 5,
    payload_filter: Optional[Dict[str, str]] = None,
    vector_weight: Optional[float] = None,
    keyword_weight: Optional[float] = None,
    use_mmr: bool = True,
) -> List[dict]:
    """Гибридный поиск: vector + keyword, с MMR-переранжированием.

    Args:
        collection: имя коллекции Qdrant.
        query: текстовый запрос.
        limit: сколько вернуть после rerank.
        payload_filter: {'source': 'historical_events'} и т.п.
        vector_weight: вес векторного скора (default из settings).
        keyword_weight: вес keyword-скора (default из settings).
        use_mmr: применять ли MMR (если False — просто top-N по combined score).

    Returns:
        Список payload'ов чанков.
    """
    vw = vector_weight if vector_weight is not None else settings.RAG_VECTOR_WEIGHT
    kw = keyword_weight if keyword_weight is not None else settings.RAG_KEYWORD_WEIGHT

    qdrant_filter = None
    if payload_filter:
        conditions = [
            FieldCondition(key=k, match=MatchValue(value=v))
            for k, v in payload_filter.items()
        ]
        qdrant_filter = Filter(must=conditions)

    # Расширенный пул: берём в 3 раза больше, чтобы было из чего rerank
    pool_size = max(limit * 3, 15)
    query_emb = _embed(query)

    try:
        result = client.query_points(
            collection_name=collection,
            query=query_emb,
            limit=pool_size,
            query_filter=qdrant_filter,
            with_payload=True,
            with_vectors=True,
        )
    except Exception as e:
        logger.error("Qdrant hybrid_search failed: %s", e)
        return []

    query_tokens = _tokenize(query)
    scored: List[Tuple[dict, List[float], float]] = []
    for hit in result.points:
        payload = hit.payload or {}
        text = payload.get("text", "")
        vec_score = float(hit.score) if hit.score is not None else 0.0
        kw_score = _keyword_score(query_tokens, text)
        combined = vw * vec_score + kw * kw_score
        vec = hit.vector if isinstance(hit.vector, list) else []
        scored.append((payload, vec, combined))

    scored.sort(key=lambda x: x[2], reverse=True)

    if use_mmr and len(scored) > 1:
        return _mmr_rerank(query_emb, scored, settings.RAG_MMR_LAMBDA, limit)
    return [p for p, _, _ in scored[:limit]]


# --- Convenience wrappers ---

def search_knowledge(query: str, limit: int = 5) -> List[dict]:
    return hybrid_search(settings.QDRANT_KNOWLEDGE_COLLECTION, query, limit)


def search_events(query: str, limit: int = 3) -> List[dict]:
    return hybrid_search(
        settings.QDRANT_KNOWLEDGE_COLLECTION,
        query,
        limit,
        payload_filter={"source": "historical_events"},
    )


def search_news(query: str, limit: int = 7) -> List[dict]:
    return hybrid_search(settings.QDRANT_NEWS_COLLECTION, query, limit)


def search_trading_history(query: str, limit: int = 3) -> List[dict]:
    return hybrid_search(settings.QDRANT_TRADING_COLLECTION, query, limit)


def search_chat_history(query: str, limit: int = 5) -> List[dict]:
    return hybrid_search(settings.QDRANT_CHAT_HISTORY_COLLECTION, query, limit)