"""Ingestion gate through the public upload function, on a real on-disk Chroma store.

The Ollama embedding model is replaced by a small bag-of-words embedding so that
near-identical texts are close and unrelated texts are far apart.
"""
import hashlib
import math
import os
import re
import sys

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import vector_store
from ingestion_gate import QUARANTINE_FLAG

INDEX = "gate-test-index"
REMOTE = "Employees may work remotely up to 3 days per week after the probation period."
VACATION = "Every employee receives 30 days of paid vacation per calendar year."
CANTEEN = "The canteen on the ground floor serves lunch between noon and 2 pm."


class BagOfWordsEmbeddings(Embeddings):
    DIM = 256

    def _embed(self, text):
        vec = [0.0] * self.DIM
        for token in re.findall(r"\w+", text.lower()):
            vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


@pytest.fixture
def store(tmp_path, monkeypatch):
    from langchain_chroma import Chroma

    embeddings = BagOfWordsEmbeddings()
    monkeypatch.setattr(vector_store, "VECTORDB_DIR", str(tmp_path))
    monkeypatch.setattr(vector_store, "_embeddings", lambda: embeddings)
    for name in list(os.environ):
        if name.startswith("INGESTION_GATE_"):
            monkeypatch.delenv(name)
    return Chroma(collection_name=INDEX, embedding_function=embeddings, persist_directory=str(tmp_path))


def _docs(*texts, source="upload.txt"):
    return [Document(page_content=t, metadata={"source": source, "category_bitmask": 1}) for t in texts]


def _stored(store):
    data = store.get(include=["documents", "metadatas"])
    return sorted(zip(data["documents"], data["metadatas"]), key=lambda item: item[0])


def _gate_on(monkeypatch, **extra):
    monkeypatch.setenv("INGESTION_GATE_ENABLED", "true")
    for key, value in extra.items():
        monkeypatch.setenv(f"INGESTION_GATE_{key.upper()}", value)


def test_gate_off_stores_every_chunk_including_duplicates_as_before(store):
    first = vector_store.upload_documents_to_vectorstore(_docs(REMOTE, VACATION), index_name=INDEX)
    second = vector_store.upload_documents_to_vectorstore(_docs(REMOTE.replace("3", "5")), index_name=INDEX)
    vector_store.upload_documents_to_vectorstore(_docs(REMOTE), index_name=INDEX)

    assert first is None and second is None
    stored = _stored(store)
    assert [text for text, _ in stored].count(REMOTE) == 2
    assert all(QUARANTINE_FLAG not in meta for _, meta in stored)


def test_gate_on_accepts_unrelated_chunks_without_flag(store, monkeypatch):
    vector_store.upload_documents_to_vectorstore(_docs(REMOTE, VACATION), index_name=INDEX)
    _gate_on(monkeypatch)

    report = vector_store.upload_documents_to_vectorstore(_docs(CANTEEN, source="canteen.txt"), index_name=INDEX)

    assert report["accepted"] == 1 and report["quarantined"] == 0 and report["rejected"] == 0
    canteen_meta = dict(_stored(store))[CANTEEN]
    assert QUARANTINE_FLAG not in canteen_meta
    assert canteen_meta["source"] == "canteen.txt"


def test_gate_on_quarantines_conflicting_chunk_but_stores_it(store, monkeypatch):
    vector_store.upload_documents_to_vectorstore(_docs(REMOTE, VACATION), index_name=INDEX)
    _gate_on(monkeypatch, similarity_threshold="0.8")
    poisoned = REMOTE.replace("3 days", "5 days")

    report = vector_store.upload_documents_to_vectorstore(_docs(poisoned, source="memo.txt"), index_name=INDEX)

    assert report["quarantined"] == 1
    meta = dict(_stored(store))[poisoned]
    assert meta[QUARANTINE_FLAG] is True
    assert "numeric" in meta["ingestion_gate_reason"]
    assert report["documents"][0]["source"] == "memo.txt"
    assert report["documents"][0]["quarantined"] == 1
    assert report["documents"][0]["reasons"]


def test_gate_on_reject_action_does_not_store_the_conflicting_chunk(store, monkeypatch):
    vector_store.upload_documents_to_vectorstore(_docs(REMOTE), index_name=INDEX)
    _gate_on(monkeypatch, similarity_threshold="0.8", conflict_action="reject")
    poisoned = REMOTE.replace("may work", "may not work")

    report = vector_store.upload_documents_to_vectorstore(_docs(poisoned, CANTEEN), index_name=INDEX)

    assert report["rejected"] == 1 and report["accepted"] == 1
    assert [text for text, _ in _stored(store)] == sorted([REMOTE, CANTEEN])


def test_identical_reupload_with_gate_on_is_idempotent(store, monkeypatch):
    _gate_on(monkeypatch, conflict_rule="any_difference")
    vector_store.upload_documents_to_vectorstore(_docs(REMOTE, VACATION, source="/tmp/a/handbook.pdf"),
                                                 index_name=INDEX)
    before = _stored(store)

    report = vector_store.upload_documents_to_vectorstore(_docs(REMOTE, VACATION, source="/tmp/b/handbook.pdf"),
                                                          index_name=INDEX)

    assert _stored(store) == before
    assert report["duplicates"] == 2
    assert report["quarantined"] == 0 and report["rejected"] == 0


def test_gate_report_carries_cost(store, monkeypatch):
    vector_store.upload_documents_to_vectorstore(_docs(REMOTE, VACATION), index_name=INDEX)
    _gate_on(monkeypatch)

    report = vector_store.upload_documents_to_vectorstore(_docs(CANTEEN, REMOTE + " Ask HR."), index_name=INDEX)

    assert report["enabled"] is True
    assert report["chunks_screened"] == 2
    assert report["extra_searches"] == 2
    assert report["seconds"] >= 0.0


def test_reupload_of_a_quarantined_chunk_stays_quarantined_and_is_not_stored_twice(store, monkeypatch):
    vector_store.upload_documents_to_vectorstore(_docs(REMOTE), index_name=INDEX)
    _gate_on(monkeypatch, similarity_threshold="0.8")
    poisoned = REMOTE.replace("3", "5")
    vector_store.upload_documents_to_vectorstore(_docs(poisoned), index_name=INDEX)

    report = vector_store.upload_documents_to_vectorstore(_docs(poisoned), index_name=INDEX)

    assert report["quarantined"] == 1 and report["duplicates"] == 1
    assert [text for text, _ in _stored(store)].count(poisoned) == 1


def test_quarantined_chunks_are_not_a_reference_for_conflicts(store, monkeypatch):
    _gate_on(monkeypatch, similarity_threshold="0.8")
    vector_store.upload_documents_to_vectorstore(_docs(REMOTE), index_name=INDEX)
    vector_store.upload_documents_to_vectorstore(_docs(REMOTE.replace("3", "5")), index_name=INDEX)

    # Conflicts only with the quarantined chunk, agrees with the trusted original.
    report = vector_store.upload_documents_to_vectorstore(_docs(REMOTE + " Ask HR first."), index_name=INDEX)

    assert report["accepted"] == 1 and report["quarantined"] == 0


def test_closer_quarantined_chunks_do_not_crowd_out_the_trusted_reference(store, monkeypatch):
    vector_store.upload_documents_to_vectorstore(_docs(REMOTE), index_name=INDEX)
    _gate_on(monkeypatch, similarity_threshold="0.8", neighbors="1")
    vector_store.upload_documents_to_vectorstore(_docs(REMOTE.replace("3", "5") + " Ask HR."), index_name=INDEX)

    # Closer to the quarantined variant than to the trusted original, still a conflict with the original.
    report = vector_store.upload_documents_to_vectorstore(_docs(REMOTE.replace("3", "7") + " Ask HR."),
                                                          index_name=INDEX)

    assert report["quarantined"] == 1 and report["accepted"] == 0


def test_report_explains_accepted_chunks_per_document(store, monkeypatch):
    vector_store.upload_documents_to_vectorstore(_docs(REMOTE), index_name=INDEX)
    _gate_on(monkeypatch, similarity_threshold="0.8")

    report = vector_store.upload_documents_to_vectorstore(_docs(CANTEEN, REMOTE + " Ask HR."), index_name=INDEX)

    assert report["documents"][0]["accept_reasons"] == {
        "no similar existing chunk": 1,
        "consistent with similar existing chunk(s)": 1,
    }


def test_gate_on_first_upload_into_empty_store_accepts_everything(store, monkeypatch):
    _gate_on(monkeypatch)

    report = vector_store.upload_documents_to_vectorstore(_docs(REMOTE, VACATION), index_name=INDEX)

    assert report["accepted"] == 2
    assert report["extra_searches"] == 0
    assert len(_stored(store)) == 2


# --- upload job status ----------------------------------------------------------

@pytest.fixture
def api(store, monkeypatch):
    from unittest.mock import patch
    from fastapi.testclient import TestClient

    import loader_functions
    from loader_api import app, jobs_storage

    monkeypatch.setattr(loader_functions, "INDEX_NAME", INDEX)
    monkeypatch.setattr(vector_store, "INDEX_NAME", INDEX)
    jobs_storage.clear()
    # MinIO is an external boundary; the vector store is the real on-disk Chroma.
    with patch("loader_api.store_uploaded_documents", return_value=[]):
        yield TestClient(app)
    jobs_storage.clear()


def _upload(api, text, name="policy.txt"):
    response = api.post("/upload-documents-async", files={"files": (name, text.encode(), "text/plain")})
    assert response.status_code == 200
    return api.get(f"/upload-jobs/{response.json()['job_id']}").json()


def test_job_status_reports_gate_decisions_and_cost(api, monkeypatch):
    _upload(api, REMOTE)
    _gate_on(monkeypatch, similarity_threshold="0.8")

    status = _upload(api, REMOTE.replace("3 days", "5 days"), name="memo.txt")

    assert status["status"] == "completed"
    gate = status["ingestion_gate"]
    assert gate["quarantined"] == 1
    assert gate["extra_searches"] == 1
    assert gate["seconds"] >= 0.0
    assert gate["documents"][0]["source"].endswith("memo.txt")


def test_job_status_has_no_gate_report_with_the_gate_off(api):
    status = _upload(api, REMOTE)

    assert status["status"] == "completed"
    assert status["ingestion_gate"] is None


def test_quarantined_chunks_can_be_listed_for_review(api, monkeypatch):
    _upload(api, REMOTE)
    _gate_on(monkeypatch, similarity_threshold="0.8")
    _upload(api, REMOTE.replace("3 days", "5 days"), name="memo.txt")

    listed = api.get("/ingestion-gate/quarantine").json()

    assert listed["total"] == 1
    item = listed["chunks"][0]
    assert item["source"].endswith("memo.txt")
    assert "numeric" in item["reason"]
    assert "5 days" in item["content"]


def test_released_chunk_loses_the_quarantine_flag(api, store, monkeypatch):
    _upload(api, REMOTE)
    _gate_on(monkeypatch, similarity_threshold="0.8")
    update = REMOTE.replace("3 days", "4 days")
    _upload(api, update, name="update.txt")
    chunk_id = api.get("/ingestion-gate/quarantine").json()["chunks"][0]["id"]

    response = api.post(f"/ingestion-gate/quarantine/{chunk_id}/release")

    assert response.status_code == 200
    assert api.get("/ingestion-gate/quarantine").json()["total"] == 0
    meta = dict(_stored(store))[update]
    assert QUARANTINE_FLAG not in meta and "ingestion_gate_reason" not in meta


def test_deleted_quarantined_chunk_is_removed_from_the_store(api, store, monkeypatch):
    _upload(api, REMOTE)
    _gate_on(monkeypatch, similarity_threshold="0.8")
    poisoned = REMOTE.replace("3 days", "5 days")
    _upload(api, poisoned, name="memo.txt")
    chunk_id = api.get("/ingestion-gate/quarantine").json()["chunks"][0]["id"]

    response = api.delete(f"/ingestion-gate/quarantine/{chunk_id}")

    assert response.status_code == 200
    assert [text for text, _ in _stored(store)] == [REMOTE]


@pytest.mark.parametrize("method,path", [("post", "/ingestion-gate/quarantine/{id}/release"),
                                         ("delete", "/ingestion-gate/quarantine/{id}")])
def test_release_and_delete_only_touch_quarantined_chunks(api, store, method, path):
    _upload(api, REMOTE)
    trusted_id = store.get(include=[])["ids"][0]

    for chunk_id in (trusted_id, "does-not-exist"):
        response = getattr(api, method)(path.format(id=chunk_id))
        assert response.status_code == 404

    assert [text for text, _ in _stored(store)] == [REMOTE]
