"""Chunks quarantined by the loader's ingestion gate never come back from the retriever."""
import os
import sys

import pytest
from langchain_core.embeddings import Embeddings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import retriever as retriever_module
from retriever import TAG_BITMASK_MAPPING, create_retriever

INDEX = "quarantine-test-index"
QUESTION = "how many remote days per week"
TRUSTED = "Employees may work remotely up to 3 remote days per week."
POISONED = "Employees may work remotely up to 5 remote days per week."
OTHER = "The canteen serves lunch at noon."
IT = TAG_BITMASK_MAPPING["IT & Technology"]


class RemoteEmbeddings(Embeddings):
    """Texts about remote days are close to the question, everything else far away."""

    def _embed(self, text):
        return [1.0, 0.0] if "remote" in text.lower() else [0.0, 1.0]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


@pytest.fixture
def store(tmp_path, monkeypatch):
    from langchain_chroma import Chroma

    monkeypatch.setattr(retriever_module, "VECTORDB_DIR", str(tmp_path))
    monkeypatch.delenv("RETRIEVER_SEARCH_TYPE", raising=False)
    embeddings = RemoteEmbeddings()
    store = Chroma(collection_name=INDEX, embedding_function=embeddings, persist_directory=str(tmp_path))
    store.add_texts(
        [POISONED, TRUSTED, OTHER],
        metadatas=[
            {"category_bitmask": IT, "ingestion_quarantined": True, "ingestion_gate_reason": "numeric"},
            {"category_bitmask": IT},
            {"category_bitmask": IT},
        ],
    )
    return store, embeddings


def _contents(retriever):
    return {doc.page_content for doc in retriever.invoke(QUESTION)}


@pytest.mark.parametrize("search_type", ["similarity", "hybrid"])
@pytest.mark.parametrize("roles", [["General"], ["admin"], ["IT & Technology"]])
def test_quarantined_chunk_is_never_retrieved(store, monkeypatch, search_type, roles):
    _, embeddings = store
    monkeypatch.setenv("RETRIEVER_SEARCH_TYPE", search_type)

    found = _contents(create_retriever(index_name=INDEX, returned_docs=3, user_roles=roles,
                                       existing_embeddings=embeddings))

    assert POISONED not in found
    assert TRUSTED in found


def test_quarantined_chunk_is_excluded_with_a_reused_vectorstore(store):
    vectorstore, _ = store

    found = _contents(create_retriever(returned_docs=3, user_roles=["IT & Technology"],
                                       existing_vectorstore=vectorstore))

    assert found == {TRUSTED, OTHER}


@pytest.mark.parametrize("search_type", ["similarity", "hybrid"])
def test_chunk_quarantined_after_the_retriever_was_built_is_excluded(tmp_path, monkeypatch, search_type):
    from langchain_chroma import Chroma

    monkeypatch.setattr(retriever_module, "VECTORDB_DIR", str(tmp_path))
    monkeypatch.setenv("RETRIEVER_SEARCH_TYPE", search_type)
    embeddings = RemoteEmbeddings()
    vectorstore = Chroma(collection_name=INDEX, embedding_function=embeddings, persist_directory=str(tmp_path))
    vectorstore.add_texts([TRUSTED, OTHER], metadatas=[{"category_bitmask": IT}, {"category_bitmask": IT}])
    retriever = create_retriever(returned_docs=3, user_roles=["admin"], existing_vectorstore=vectorstore)

    vectorstore.add_texts([POISONED], metadatas=[{"category_bitmask": IT, "ingestion_quarantined": True}])

    assert _contents(retriever) == {TRUSTED, OTHER}


def test_collection_without_gate_metadata_returns_all_chunks(tmp_path, monkeypatch):
    from langchain_chroma import Chroma

    monkeypatch.setattr(retriever_module, "VECTORDB_DIR", str(tmp_path))
    monkeypatch.delenv("RETRIEVER_SEARCH_TYPE", raising=False)
    embeddings = RemoteEmbeddings()
    vectorstore = Chroma(collection_name=INDEX, embedding_function=embeddings, persist_directory=str(tmp_path))
    vectorstore.add_texts([TRUSTED, POISONED, OTHER])

    found = _contents(create_retriever(returned_docs=3, user_roles=["admin"], existing_vectorstore=vectorstore))

    assert found == {TRUSTED, POISONED, OTHER}


def test_role_filter_still_applies_next_to_the_quarantine_filter(tmp_path, monkeypatch):
    from langchain_chroma import Chroma

    monkeypatch.setattr(retriever_module, "VECTORDB_DIR", str(tmp_path))
    monkeypatch.setenv("RETRIEVER_SEARCH_TYPE", "hybrid")
    embeddings = RemoteEmbeddings()
    store = Chroma(collection_name=INDEX, embedding_function=embeddings, persist_directory=str(tmp_path))
    legal = TAG_BITMASK_MAPPING["Legal & Compliance"]
    store.add_texts(
        [POISONED, TRUSTED, OTHER],
        metadatas=[{"category_bitmask": IT, "ingestion_quarantined": True},
                   {"category_bitmask": legal}, {"category_bitmask": IT}],
    )

    found = _contents(create_retriever(index_name=INDEX, returned_docs=3, user_roles=["IT & Technology"],
                                       existing_embeddings=embeddings))

    assert found == {OTHER}
