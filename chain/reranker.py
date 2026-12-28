"""Optional cross-encoder reranking of the retrieved candidates.

Off unless RETRIEVER_RERANKER_MODEL is set. The base retriever (similarity or
hybrid, with its role filter) fetches a candidate pool; the cross-encoder
re-sorts it and keeps the final documents. Needs the optional dependency in
requirements-reranker.txt, which is imported only when reranking is enabled.
"""
import contextlib
import contextvars
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

DEFAULT_POOL_SIZE = 50
_CACHE_SIZE = 16

logger = logging.getLogger("rag.reranker")

_models: dict[str, Any] = {}
# The chain retrieves twice per question (sources and prompt context); cached
# scores keep that at one model call.
_scores: dict[tuple, list[float]] = {}
_lock = threading.Lock()
_fallbacks = 0
_collected: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar("reranker_stats", default=None)


@dataclass(frozen=True)
class RerankerSettings:
    model: str
    pool_size: int
    final_size: int


def _positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def reranker_settings(returned_docs: int) -> Optional[RerankerSettings]:
    """Settings read per call; None when reranking is off (the default)."""
    model = (os.environ.get("RETRIEVER_RERANKER_MODEL") or "").strip()
    if not model:
        return None
    pool = _positive_int("RETRIEVER_RERANKER_POOL_SIZE", DEFAULT_POOL_SIZE)
    final = _positive_int("RETRIEVER_RERANKER_TOP_K", returned_docs)
    if pool < final:
        raise ValueError(f"RETRIEVER_RERANKER_POOL_SIZE ({pool}) is below the final size ({final})")
    return RerankerSettings(model, pool, final)


def load_model(model: str) -> Any:
    """Cross-encoder for ``<name>`` or ``<name>@<revision>``, loaded once."""
    with _lock:
        if model in _models:
            return _models[model]
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ValueError(
                "RETRIEVER_RERANKER_MODEL is set but sentence-transformers is missing; "
                "install chain/requirements-reranker.txt"
            ) from exc
        name, _, revision = model.partition("@")
        try:
            loaded = CrossEncoder(name, revision=revision) if revision else CrossEncoder(name)
        except Exception as exc:
            raise ValueError(f"Cannot load reranker model {model!r}: {exc}") from exc
        _models[model] = loaded
        return loaded


def _score(model: str, query: str, docs: list[Document]) -> tuple[list[float], float]:
    key = (model, query, tuple(doc.page_content for doc in docs))
    with _lock:
        cached = _scores.get(key)
    if cached is not None:
        return cached, 0.0
    started = time.perf_counter()
    scores = [float(s) for s in load_model(model).predict([(query, doc.page_content) for doc in docs])]
    seconds = time.perf_counter() - started
    with _lock:
        if len(_scores) >= _CACHE_SIZE:
            _scores.pop(next(iter(_scores)))
        _scores[key] = scores
    return scores, seconds


def rerank(settings: RerankerSettings, query: str, docs: list[Document]) -> list[Document]:
    """Best ``final_size`` documents; the retrieval order if scoring fails."""
    global _fallbacks
    fallback = False
    seconds = 0.0
    ranked = docs
    if docs:
        try:
            scores, seconds = _score(settings.model, query, docs)
            # Stable sort: ties keep the retrieval order.
            ranked = [docs[i] for i in sorted(range(len(docs)), key=lambda i: -scores[i])]
        except Exception as exc:  # noqa: BLE001 -- reranking must never fail a request
            fallback = True
            with _lock:
                _fallbacks += 1
                count = _fallbacks
            logger.warning("reranker_fallback model=%s count=%d error=%s", settings.model, count, exc)
    final = ranked[: settings.final_size]
    logger.info(
        "reranker model=%s pool=%d final=%d seconds=%.3f fallback=%s",
        settings.model, len(docs), len(final), seconds, fallback,
    )
    calls = _collected.get()
    if calls is not None:
        calls.append(
            {"model": settings.model, "pool_size": len(docs), "final_size": len(final),
             "seconds": seconds, "fallback": fallback}
        )
    return final


class RerankingRetriever(BaseRetriever):
    """Re-sorts the candidate pool of ``base`` with a cross-encoder."""

    base: BaseRetriever
    settings: Any

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        docs = self.base.invoke(query, config={"callbacks": run_manager.get_child()})
        return rerank(self.settings, query, docs)


@contextlib.contextmanager
def collect_stats() -> Iterator[list[dict]]:
    """Collect one entry per rerank call made in this context (request)."""
    calls: list[dict] = []
    token = _collected.set(calls)
    try:
        yield calls
    finally:
        _collected.reset(token)


def summarize(calls: list[dict]) -> Optional[dict]:
    """Per-request summary for the API response; None when nothing was reranked."""
    if not calls:
        return None
    return {
        "model": calls[-1]["model"],
        "pool_size": max(c["pool_size"] for c in calls),
        "final_size": max(c["final_size"] for c in calls),
        "seconds": round(sum(c["seconds"] for c in calls), 4),
        "fallback": any(c["fallback"] for c in calls),
    }


def fallback_count() -> int:
    """Rerank calls that fell back to the retrieval order since start."""
    return _fallbacks


def reset() -> None:
    """Drop loaded models, cached scores and counters (tests)."""
    global _fallbacks
    with _lock:
        _models.clear()
        _scores.clear()
        _fallbacks = 0
