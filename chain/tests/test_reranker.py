"""Optional cross-encoder reranking through the public create_retriever factory.

Uses a real on-disk Chroma collection; only the cross-encoder itself
(sentence-transformers, an optional dependency) is replaced by a fake module.
"""
import os
import sys
import types
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import reranker as reranker_module
import retriever as retriever_module
from retriever import TAG_BITMASK_MAPPING, create_retriever

INDEX = "rerank-test-index"
MODEL = "org/cross-encoder"

GUIDE = "General troubleshooting guide for printers"
ERROR_CODE = "Error code XJ-4471 means the fuser unit failed"
DRIVER = "Printer driver installation steps"
QUESTION = "what does XJ-4471 mean on my printer"


class PrinterEmbeddings(Embeddings):
    """Dense search ranks every text mentioning 'printer' before all others."""

    def _embed(self, text: str) -> list[float]:
        return [1.0, 0.0] if "printer" in text.lower() else [0.0, 1.0]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


class FakeCrossEncoder:
    """Scores the error-code document highest; records what it was asked."""

    loaded: list = []
    pools: list = []
    fails = False

    def __init__(self, name, revision=None):
        if name != MODEL:
            raise OSError(f"{name} is not a valid model identifier")
        type(self).loaded.append((name, revision))

    def predict(self, pairs):
        if type(self).fails:
            raise RuntimeError("CUDA out of memory")
        type(self).pools.append(len(pairs))
        return [1.0 if "XJ-4471" in text else 0.0 for _, text in pairs]


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in ("MODEL", "POOL_SIZE", "TOP_K"):
        monkeypatch.delenv(f"RETRIEVER_RERANKER_{name}", raising=False)
    monkeypatch.delenv("RETRIEVER_SEARCH_TYPE", raising=False)
    FakeCrossEncoder.loaded, FakeCrossEncoder.pools, FakeCrossEncoder.fails = [], [], False
    fake = types.ModuleType("sentence_transformers")
    fake.CrossEncoder = FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    reranker_module.reset()
    yield
    reranker_module.reset()


def _store(path, metadatas):
    from langchain_chroma import Chroma

    store = Chroma(collection_name=INDEX, embedding_function=PrinterEmbeddings(), persist_directory=str(path))
    store.add_texts([GUIDE, DRIVER, ERROR_CODE], metadatas=metadatas)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(retriever_module, "VECTORDB_DIR", str(tmp_path))
    _store(tmp_path, [{"source": "guide"}, {"source": "driver"}, {"source": "error"}])


def _retrieve(returned_docs=2, **kwargs):
    retriever = create_retriever(
        index_name=INDEX, returned_docs=returned_docs, existing_embeddings=PrinterEmbeddings(), **kwargs
    )
    return [doc.page_content for doc in retriever.invoke(QUESTION)]


def _enable(monkeypatch, pool=3, top_k=None, model=MODEL):
    monkeypatch.setenv("RETRIEVER_RERANKER_MODEL", model)
    monkeypatch.setenv("RETRIEVER_RERANKER_POOL_SIZE", str(pool))
    if top_k is not None:
        monkeypatch.setenv("RETRIEVER_RERANKER_TOP_K", str(top_k))


def test_off_by_default_keeps_the_retrieval_order_and_needs_no_dependency(corpus, monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import would fail

    assert set(_retrieve()) == {GUIDE, DRIVER}


def test_reranker_picks_the_final_documents_from_the_larger_pool(corpus, monkeypatch):
    _enable(monkeypatch, pool=3)

    found = _retrieve(returned_docs=2)

    assert found[0] == ERROR_CODE and len(found) == 2
    assert FakeCrossEncoder.pools == [3]


def test_final_size_setting_overrides_the_returned_documents(corpus, monkeypatch):
    _enable(monkeypatch, pool=3, top_k=1)

    assert _retrieve(returned_docs=2) == [ERROR_CODE]


def test_revision_pins_the_weights_and_the_model_is_loaded_once(corpus, monkeypatch):
    _enable(monkeypatch, model=f"{MODEL}@abc123")

    _retrieve()
    _retrieve()

    assert FakeCrossEncoder.loaded == [(MODEL, "abc123")]


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"pool": 3, "top_k": 4}, "below the final size"),
        ({"pool": 0}, "positive"),
        ({"pool": "many"}, "POOL_SIZE"),
        ({"model": "org/unknown"}, "org/unknown"),
    ],
)
def test_invalid_settings_are_rejected(corpus, monkeypatch, settings, message):
    _enable(monkeypatch, **settings)

    with pytest.raises(ValueError, match=message):
        _retrieve()


def test_missing_dependency_is_named(corpus, monkeypatch):
    _enable(monkeypatch)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    with pytest.raises(ValueError, match="requirements-reranker.txt"):
        _retrieve()


def test_scoring_error_falls_back_to_the_retrieval_order_and_is_counted(corpus, monkeypatch, caplog):
    dense = _retrieve()
    _enable(monkeypatch)
    FakeCrossEncoder.fails = True

    assert _retrieve() == dense
    assert reranker_module.fallback_count() == 1
    assert "CUDA out of memory" in caplog.text


def test_role_filter_stays_upstream_of_the_reranker(tmp_path, monkeypatch):
    monkeypatch.setattr(retriever_module, "VECTORDB_DIR", str(tmp_path))
    it_mask = TAG_BITMASK_MAPPING["IT & Technology"]
    legal_mask = TAG_BITMASK_MAPPING["Legal & Compliance"]
    _store(tmp_path, [{"category_bitmask": m} for m in (it_mask, it_mask, legal_mask)])
    _enable(monkeypatch)

    assert set(_retrieve(user_roles=["IT & Technology"])) == {GUIDE, DRIVER}
    assert FakeCrossEncoder.pools == [2]


def test_reranker_works_on_hybrid_candidates(corpus, monkeypatch):
    monkeypatch.setenv("RETRIEVER_SEARCH_TYPE", "hybrid")
    _enable(monkeypatch, top_k=1)

    assert _retrieve() == [ERROR_CODE]


def _ask(client):
    with patch("handle_llms.load_llm_model", return_value=_model()):
        return client.post(
            "/call_llm", json={"question": QUESTION, "used_model": "openai"}
        )


def _model():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    return FakeListChatModel(responses=["The fuser unit failed."])


@pytest.fixture
def api(corpus, monkeypatch):
    import handle_llms
    from chain_api import app

    monkeypatch.setattr(retriever_module, "INDEX_NAME", INDEX)
    monkeypatch.setenv("RETRIEVER_TOP_K", "2")
    monkeypatch.setenv("DISABLE_QUERY_REFINEMENT", "true")
    real = handle_llms.create_retriever
    monkeypatch.setattr(
        handle_llms,
        "create_retriever",
        lambda **kwargs: real(existing_embeddings=PrinterEmbeddings(), **kwargs),
    )
    return app


def test_call_llm_reports_the_reranker_and_scores_each_question_once(api, monkeypatch):
    _enable(monkeypatch, pool=3)

    body = _ask(TestClient(api)).json()

    stats = body["reranker"]
    assert (stats["model"], stats["pool_size"], stats["final_size"], stats["fallback"]) == (MODEL, 3, 2, False)
    assert stats["seconds"] >= 0
    # Sources and prompt context retrieve separately; the model scores once.
    assert FakeCrossEncoder.pools == [3]
    assert body["relevant_documents"][0] == f"error->{ERROR_CODE}"


def test_each_request_scores_and_times_its_own_candidates(api, monkeypatch):
    _enable(monkeypatch, pool=3)
    client = TestClient(api)

    _ask(client)
    _ask(client)

    assert FakeCrossEncoder.pools == [3, 3]


def test_call_llm_has_no_reranker_field_when_off(api):
    assert "reranker" not in _ask(TestClient(api)).json()


def test_startup_fails_on_an_unknown_model(api, monkeypatch):
    _enable(monkeypatch, model="org/unknown")

    with pytest.raises(ValueError, match="org/unknown"):
        with TestClient(api):
            pass


@pytest.mark.asyncio
async def test_mcp_document_policy_runs_before_the_reranker(corpus, monkeypatch, tmp_path):
    from mcp_integration.config import MCPConfig
    from mcp_integration.execution import answer_with_mcp
    from mcp_integration.identity import Identity
    from prompts.promt_manager import PromptKey

    masked = tmp_path / "masked"
    monkeypatch.setattr(retriever_module, "VECTORDB_DIR", str(masked))
    monkeypatch.setattr(retriever_module, "INDEX_NAME", INDEX)
    general = TAG_BITMASK_MAPPING["General"]
    legal = TAG_BITMASK_MAPPING["Legal & Compliance"]
    # A General user gets no Chroma filter; only the MCP policy denies Legal.
    _store(masked, [{"category_bitmask": m} for m in (general, general, legal)])
    monkeypatch.setenv("RETRIEVER_TOP_K", "2")
    monkeypatch.setenv("DISABLE_QUERY_REFINEMENT", "true")
    _enable(monkeypatch, pool=3)
    real = retriever_module.create_retriever
    monkeypatch.setattr(
        retriever_module,
        "create_retriever",
        lambda **kwargs: real(existing_embeddings=PrinterEmbeddings(), **kwargs),
    )
    request = types.SimpleNamespace(
        question=QUESTION, retrieval="context", prompt_key=PromptKey.SOURCE,
        used_model="openai", chat_history=[],
    )

    with patch("handle_llms.load_llm_model", return_value=_model()), \
         patch("mcp_integration.execution.run_tool_loop", return_value=_answer()):
        result = await answer_with_mcp(request, Identity("alice", ("General",)), MCPConfig(servers=[]))

    assert FakeCrossEncoder.pools == [2]
    assert not any(ERROR_CODE in doc for doc in result["relevant_documents"])


def _answer():
    from langchain_core.messages import AIMessage

    return AIMessage(content="done")


def test_failed_scoring_still_reports_the_time_it_took(corpus, monkeypatch):
    clock = iter([10.0, 10.25])
    monkeypatch.setattr(reranker_module.time, "perf_counter", lambda: next(clock))
    _enable(monkeypatch)
    FakeCrossEncoder.fails = True

    with reranker_module.collect_stats() as calls:
        _retrieve()

    assert calls[0]["fallback"] is True and calls[0]["seconds"] == 0.25
