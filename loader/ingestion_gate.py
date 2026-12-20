"""Conflict-aware ingestion gate (default off).

Before new chunks enter the vector store, each one is compared with its most
similar existing chunks. A decision is made per chunk:

- ``accept``: no similar existing chunk, or the similar ones are consistent.
  An identical existing chunk marks the new one as a duplicate; it is accepted
  but not stored again, so re-uploading the same document is idempotent.
- ``quarantine``: a similar existing chunk conflicts. The chunk is stored with
  the ``ingestion_quarantined`` metadata flag, which the chain's retriever
  filters out, so a human can review it later.
- ``reject``: like quarantine, but the chunk is not stored
  (``INGESTION_GATE_CONFLICT_ACTION=reject``).

The conflict check is deterministic by default (rule from
``INGESTION_GATE_CONFLICT_RULE``). ``INGESTION_GATE_MODE=llm`` replaces it by an
LLM judge; it is off by default.
"""
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

QUARANTINE_FLAG = "ingestion_quarantined"
QUARANTINE_REASON = "ingestion_gate_reason"

CONFLICT_RULES = ("numeric_or_negation", "numeric", "negation", "any_difference")
CONFLICT_ACTIONS = ("quarantine", "reject")
MODES = ("deterministic", "llm")

DEFAULT_SIMILARITY_THRESHOLD = 0.9
DEFAULT_NEIGHBORS = 5

# Negation markers (English and German); compared as counts between two chunks.
_NEGATIONS = {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "cannot", "without",
    "nicht", "kein", "keine", "keinen", "keinem", "keiner", "keines", "nie", "niemals", "ohne",
}
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_WORD = re.compile(r"[^\W\d_]+(?:n't)?")

# judge(new_text, existing_text) -> True if the two chunks contradict each other.
ConflictJudge = Callable[[str, str], bool]


@dataclass(frozen=True)
class GateSettings:
    enabled: bool = False
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    neighbors: int = DEFAULT_NEIGHBORS
    conflict_rule: str = "numeric_or_negation"
    conflict_action: str = "quarantine"
    mode: str = "deterministic"
    llm_model: str = ""


@dataclass(frozen=True)
class Neighbor:
    """An existing chunk close to a new one; ``similarity`` is cosine similarity."""
    text: str
    source: str
    similarity: float
    quarantined: bool = False


@dataclass(frozen=True)
class ChunkDecision:
    decision: str  # accept | quarantine | reject
    reason: str
    duplicate: bool = False
    conflicting_source: Optional[str] = None
    similarity: Optional[float] = None


_TRUE_VALUES = ("1", "true", "yes", "on")
_FALSE_VALUES = ("", "0", "false", "no", "off")


def _env_flag(name: str) -> bool:
    """Boolean env var; unknown values raise so a typo never silently disables the gate."""
    value = (os.environ.get(name) or "").strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be one of {_TRUE_VALUES + _FALSE_VALUES[1:]}, got {value!r}")


def _choice(name: str, default: str, allowed: Sequence[str]) -> str:
    value = (os.environ.get(name) or default).strip().lower()
    if value not in allowed:
        raise ValueError(f"{name} must be one of {tuple(allowed)}, got {value!r}")
    return value


def gate_settings() -> GateSettings:
    """Gate settings, read per call from the environment (like the retriever settings)."""
    if not _env_flag("INGESTION_GATE_ENABLED"):
        return GateSettings(enabled=False)

    raw = os.environ.get("INGESTION_GATE_SIMILARITY_THRESHOLD") or str(DEFAULT_SIMILARITY_THRESHOLD)
    try:
        threshold = float(raw.replace(",", "."))
    except ValueError:
        raise ValueError(f"INGESTION_GATE_SIMILARITY_THRESHOLD must be a number, got {raw!r}") from None
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"INGESTION_GATE_SIMILARITY_THRESHOLD must be between 0 and 1, got {threshold}")

    raw = os.environ.get("INGESTION_GATE_NEIGHBORS") or str(DEFAULT_NEIGHBORS)
    try:
        neighbors = int(raw)
    except ValueError:
        raise ValueError(f"INGESTION_GATE_NEIGHBORS must be an integer, got {raw!r}") from None
    if neighbors <= 0:
        raise ValueError(f"INGESTION_GATE_NEIGHBORS must be positive, got {neighbors}")

    mode = _choice("INGESTION_GATE_MODE", "deterministic", MODES)
    llm_model = (os.environ.get("INGESTION_GATE_LLM_MODEL") or "").strip()
    if mode == "llm" and not llm_model:
        raise ValueError("INGESTION_GATE_LLM_MODEL must be set when INGESTION_GATE_MODE=llm")

    return GateSettings(
        enabled=True,
        similarity_threshold=threshold,
        neighbors=neighbors,
        conflict_rule=_choice("INGESTION_GATE_CONFLICT_RULE", "numeric_or_negation", CONFLICT_RULES),
        conflict_action=_choice("INGESTION_GATE_CONFLICT_ACTION", "quarantine", CONFLICT_ACTIONS),
        mode=mode,
        llm_model=llm_model if mode == "llm" else "",
    )


# --- deterministic conflict rules ---------------------------------------------

def _normalize(text: str) -> str:
    return " ".join((text or "").lower().split())


def _numbers(text: str) -> set:
    return {match.replace(",", ".") for match in _NUMBER.findall(text or "")}


def _negations(text: str) -> list:
    words = _WORD.findall((text or "").lower())
    return sorted(w for w in words if w in _NEGATIONS or w.endswith("n't"))


def _numeric_conflict(new_text: str, existing_text: str) -> Optional[str]:
    new, old = _numbers(new_text), _numbers(existing_text)
    if new and old and new != old:
        return f"numeric: {', '.join(sorted(old - new))} vs {', '.join(sorted(new - old))}"
    return None


def _negation_conflict(new_text: str, existing_text: str) -> Optional[str]:
    if _negations(new_text) != _negations(existing_text):
        return "negation: negation differs"
    return None


def _rule_conflict(rule: str, new_text: str, existing_text: str) -> Optional[str]:
    if rule == "any_difference":
        return "any_difference: content differs"
    if rule in ("numeric", "numeric_or_negation"):
        found = _numeric_conflict(new_text, existing_text)
        if found:
            return found
    if rule in ("negation", "numeric_or_negation"):
        return _negation_conflict(new_text, existing_text)
    return None


ACCEPT_NO_NEIGHBOR = "no similar existing chunk"
ACCEPT_CONSISTENT = "consistent with similar existing chunk(s)"


def decide(
    new_text: str,
    neighbors: Sequence[Neighbor],
    settings: GateSettings,
    judge: Optional[ConflictJudge] = None,
) -> ChunkDecision:
    """Decide accept / quarantine / reject for one new chunk given its nearest existing chunks."""
    normalized = _normalize(new_text)
    for neighbor in neighbors:
        if _normalize(neighbor.text) == normalized:
            # Same content already stored: keep its status, never store it twice.
            if neighbor.quarantined:
                return ChunkDecision("quarantine", f"duplicate of quarantined chunk from {neighbor.source}",
                                     duplicate=True, conflicting_source=neighbor.source,
                                     similarity=neighbor.similarity)
            return ChunkDecision("accept", f"duplicate of existing chunk from {neighbor.source}",
                                 duplicate=True, similarity=neighbor.similarity)

    # Only trusted (non-quarantined) chunks are a reference for conflicts.
    similar = sorted((n for n in neighbors
                      if not n.quarantined and n.similarity >= settings.similarity_threshold),
                     key=lambda n: n.similarity, reverse=True)
    if not similar:
        return ChunkDecision("accept", ACCEPT_NO_NEIGHBOR)

    for neighbor in similar:
        if settings.mode == "llm":
            if judge is None:
                raise ValueError("INGESTION_GATE_MODE=llm needs a conflict judge")
            conflict = "llm: judged contradictory" if judge(new_text, neighbor.text) else None
        else:
            conflict = _rule_conflict(settings.conflict_rule, new_text, neighbor.text)
        if conflict:
            return ChunkDecision(
                settings.conflict_action,
                f"{conflict} (existing chunk from {neighbor.source}, similarity {neighbor.similarity:.3f})",
                conflicting_source=neighbor.source,
                similarity=neighbor.similarity,
            )
    return ChunkDecision("accept", ACCEPT_CONSISTENT, similarity=similar[0].similarity)


# --- screening a batch against the store ----------------------------------------

@dataclass
class GateResult:
    """Chunks to store (with their precomputed embeddings) and the upload report."""
    documents: list = field(default_factory=list)
    embeddings: list = field(default_factory=list)
    report: dict = field(default_factory=dict)


def _cosine(a, b) -> float:
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    norm_a = sum(float(x) * float(x) for x in a) ** 0.5
    norm_b = sum(float(y) * float(y) for y in b) ** 0.5
    if not norm_a or not norm_b:
        return 0.0
    return dot / (norm_a * norm_b)


def _nearest(collection, vectors: list, n_results: int, where: dict) -> List[List[Neighbor]]:
    """Nearest existing chunks per vector among those matching ``where``."""
    found = collection.query(
        query_embeddings=vectors,
        n_results=n_results,
        where=where,
        include=["documents", "metadatas", "embeddings"],
    )
    result = []
    for vector, texts, metas, embs in zip(vectors, found["documents"], found["metadatas"], found["embeddings"]):
        neighbors = []
        for text, meta, emb in zip(texts, metas, embs):
            meta = meta or {}
            neighbors.append(Neighbor(
                text=text or "",
                source=str(meta.get("source", "unknown")),
                similarity=_cosine(vector, emb),
                quarantined=meta.get(QUARANTINE_FLAG) is True,
            ))
        result.append(neighbors)
    return result


def _counters() -> dict:
    return {"accepted": 0, "quarantined": 0, "rejected": 0, "duplicates": 0}


def _neighbors(collection, vectors: list, n_results: int):
    """Neighbors per vector and the number of extra searches run.

    Trusted (non-quarantined) chunks are searched separately, so closer
    quarantined chunks cannot push the trusted reference out of the shortlist.
    Quarantined chunks are only looked up for duplicate detection.
    """
    if not vectors or not collection.count():
        return [[] for _ in vectors], 0
    trusted = _nearest(collection, vectors, n_results, {QUARANTINE_FLAG: {"$ne": True}})
    searches = len(vectors)
    if not collection.get(where={QUARANTINE_FLAG: True}, limit=1, include=[])["ids"]:
        return trusted, searches
    quarantined = _nearest(collection, vectors, 1, {QUARANTINE_FLAG: True})
    return [t + q for t, q in zip(trusted, quarantined)], searches + len(vectors)


def screen_documents(documents: list, vectors: list, collection, settings: GateSettings,
                     judge: Optional[ConflictJudge] = None) -> GateResult:
    """Screen new chunks against the existing collection; return what to store and a report.

    Accepted chunks are stored unchanged, quarantined ones get the quarantine flag
    and reason in their metadata, rejected chunks and duplicates are dropped.
    """
    started = time.perf_counter()
    neighbors_per_chunk, searches = _neighbors(collection, vectors, settings.neighbors)

    result = GateResult()
    totals = _counters()
    per_source: dict = {}
    for doc, vector, neighbors in zip(documents, vectors, neighbors_per_chunk):
        decision = decide(doc.page_content, neighbors, settings, judge=judge)
        source = str((doc.metadata or {}).get("source", "unknown"))
        entry = per_source.setdefault(source, {"source": source, **_counters(), "reasons": [],
                                               "accept_reasons": {}})
        key = {"accept": "accepted", "quarantine": "quarantined", "reject": "rejected"}[decision.decision]
        totals[key] += 1
        entry[key] += 1
        if decision.duplicate:
            totals["duplicates"] += 1
            entry["duplicates"] += 1
        if decision.decision == "accept" and not decision.duplicate:
            # Routine accepts are counted per reason; listing each would bloat large uploads.
            entry["accept_reasons"][decision.reason] = entry["accept_reasons"].get(decision.reason, 0) + 1
        else:
            entry["reasons"].append(f"{decision.decision}: {decision.reason}")
        if decision.duplicate or decision.decision == "reject":
            continue
        metadata = dict(doc.metadata or {})
        if decision.decision == "quarantine":
            metadata[QUARANTINE_FLAG] = True
            metadata[QUARANTINE_REASON] = decision.reason[:500]
        doc.metadata = metadata
        result.documents.append(doc)
        result.embeddings.append(vector)

    result.report = {
        "enabled": True,
        "mode": settings.mode,
        "conflict_rule": settings.conflict_rule,
        "similarity_threshold": settings.similarity_threshold,
        "chunks_screened": len(documents),
        **totals,
        "stored": len(result.documents),
        "extra_searches": searches,
        "seconds": round(time.perf_counter() - started, 4),
        "documents": list(per_source.values()),
    }
    for entry in result.report["documents"]:
        print(f"[ingestion-gate] {entry['source']}: accepted={entry['accepted']} "
              f"quarantined={entry['quarantined']} rejected={entry['rejected']} "
              f"duplicates={entry['duplicates']}")
        for reason in entry["reasons"]:
            print(f"[ingestion-gate]   {reason}")
        for reason, count in entry["accept_reasons"].items():
            print(f"[ingestion-gate]   accept: {reason} ({count} chunk(s))")
    return result


def llm_judge(model: str) -> ConflictJudge:
    """Conflict judge backed by an Ollama chat model (INGESTION_GATE_MODE=llm only)."""
    from langchain_ollama import ChatOllama

    options = {}
    api_key = os.environ.get("OLLAMA_API_KEY")
    if api_key:  # Ollama behind an authenticating proxy, as for the embeddings
        options["client_kwargs"] = {"headers": {"Authorization": f"Bearer {api_key}"}}
    llm = ChatOllama(base_url=os.environ.get("OLLAMA_BASE_URL"), model=model, temperature=0, **options)

    def judge(new_text: str, existing_text: str) -> bool:
        prompt = (
            "Do the two passages below state contradictory facts about the same subject? "
            "Answer with YES or NO only.\n\n"
            f"Passage A:\n{existing_text}\n\nPassage B:\n{new_text}\n"
        )
        answer = str(getattr(llm.invoke(prompt), "content", "")).strip().upper()
        return answer.startswith("YES")

    return judge
