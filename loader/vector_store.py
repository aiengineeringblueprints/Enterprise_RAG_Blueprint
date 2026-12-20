import os
import uuid
from typing import Optional, List

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

try:
    from ingestion_gate import QUARANTINE_FLAG, QUARANTINE_REASON, gate_settings, llm_judge, screen_documents
except ImportError:  # imported as package module (loader.vector_store)
    from loader.ingestion_gate import (QUARANTINE_FLAG, QUARANTINE_REASON, gate_settings, llm_judge,
                                       screen_documents)

load_dotenv()
VECTORSTORE = "local"
EMBEDDING_SOURCE = os.environ.get("EMBEDDING_SOURCE")  # "ollama" or "openai"
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL")
INDEX_NAME = os.environ.get("INDEX_NAME", "langchain-test-index")
# Shared directory for local vector store persistence (mounted into loader + chain)
VECTORDB_DIR = os.environ.get("VECTORDB_DIR", "/data/vectordb")
# The chain must query with the same model (chain/retriever.py).
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"


def _embeddings() -> OllamaEmbeddings:
    options = {}
    api_key = os.environ.get("OLLAMA_API_KEY")
    if api_key:  # Ollama behind an authenticating proxy
        options["client_kwargs"] = {"headers": {"Authorization": f"Bearer {api_key}"}}
    return OllamaEmbeddings(
        base_url=os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL),
        model=os.environ.get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL,
        **options,
    )


def _gated_add(vectorstore, embeddings, documents: List[Document], settings) -> dict:
    """Screen chunks with the ingestion gate, store the kept ones, return the gate report."""
    vectors = embeddings.embed_documents([doc.page_content for doc in documents]) if documents else []
    judge = llm_judge(settings.llm_model) if settings.mode == "llm" else None
    result = screen_documents(documents, vectors, vectorstore._collection, settings, judge=judge)
    if result.documents:
        # Reuse the embeddings computed for screening instead of embedding twice.
        vectorstore._collection.add(
            ids=[str(uuid.uuid4()) for _ in result.documents],
            embeddings=result.embeddings,
            documents=[doc.page_content for doc in result.documents],
            metadatas=[doc.metadata for doc in result.documents],
        )
    return result.report


def upload_documents_to_vectorstore(all_splits: List[Document], index_name: Optional[str] = None) -> Optional[dict]:
    """Add document chunks to the configured vector store (local Chroma by default).

    With INGESTION_GATE_ENABLED the chunks are screened first (see ingestion_gate.py)
    and the gate report is returned; with the gate off (default) every chunk is
    added unchanged and None is returned.
    """
    if index_name is None:
        index_name = INDEX_NAME

    documents: List[Document] = []
    for i in range(len(all_splits)):
        metadata = all_splits[i].metadata.copy() if all_splits[i].metadata else {"source": "unknown"}
        split = Document(page_content=all_splits[i].page_content, metadata=metadata)
        documents.append(split)

    # Ensure persistence directory exists (shared volume across containers)
    os.makedirs(VECTORDB_DIR, exist_ok=True)

    print(f"Uploading {len(documents)} documents to local Chroma at {VECTORDB_DIR}, collection={index_name}")
    embeddings = _embeddings()
    vectorstore = Chroma(
        collection_name=index_name,
        embedding_function=embeddings,
        persist_directory=VECTORDB_DIR,
    )
    settings = gate_settings()
    report = None
    if settings.enabled:
        report = _gated_add(vectorstore, embeddings, documents, settings)
    else:
        vectorstore.add_documents(documents)

    # Persist compatibility across Chroma versions:
    # - chromadb <0.5 used client.persist()
    # - chromadb >=0.5 persists automatically (no persist method on the VectorStore)
    persist_fn = getattr(vectorstore, "persist", None)
    client = getattr(vectorstore, "_client", None)
    if callable(persist_fn):
        try:
            persist_fn()
        except Exception:
            pass
    elif client is not None and callable(getattr(client, "persist", None)):
        try:
            client.persist()  # type: ignore[attr-defined]
        except Exception:
            pass
    if report is None:
        print(f"Successfully uploaded {len(documents)} documents to local Chroma store.")
    else:
        print(f"Ingestion gate stored {report['stored']} of {len(documents)} chunks "
              f"(quarantined={report['quarantined']}, rejected={report['rejected']}, "
              f"duplicates={report['duplicates']}).")
    return report


def _gate_vectorstore(index_name: Optional[str]) -> Chroma:
    return Chroma(
        collection_name=index_name or INDEX_NAME,
        embedding_function=_embeddings(),
        persist_directory=VECTORDB_DIR,
    )


def _is_quarantined(vectorstore: Chroma, chunk_id: str) -> bool:
    found = vectorstore.get(ids=[chunk_id], include=["metadatas"])
    return bool(found["ids"]) and (found["metadatas"][0] or {}).get(QUARANTINE_FLAG) is True


def release_quarantined_chunk(chunk_id: str, index_name: Optional[str] = None) -> bool:
    """Make a quarantined chunk retrievable again; False if it is not quarantined."""
    vectorstore = _gate_vectorstore(index_name)
    if not _is_quarantined(vectorstore, chunk_id):
        return False
    # Chroma merges metadata on update; None removes a key.
    vectorstore._collection.update(ids=[chunk_id], metadatas=[{QUARANTINE_FLAG: None, QUARANTINE_REASON: None}])
    return True


def delete_quarantined_chunk(chunk_id: str, index_name: Optional[str] = None) -> bool:
    """Remove a quarantined chunk from the store; False if it is not quarantined."""
    vectorstore = _gate_vectorstore(index_name)
    if not _is_quarantined(vectorstore, chunk_id):
        return False
    vectorstore.delete(ids=[chunk_id])
    return True


def list_quarantined_chunks(limit: int = 100, index_name: Optional[str] = None) -> dict:
    """Chunks the ingestion gate quarantined (stored, excluded from retrieval), for human review."""
    vectorstore = _gate_vectorstore(index_name)
    where = {QUARANTINE_FLAG: True}
    total = len(vectorstore.get(where=where, include=[])["ids"])
    data = vectorstore.get(where=where, limit=limit, include=["documents", "metadatas"])
    chunks = [
        {
            "id": chunk_id,
            "source": (meta or {}).get("source", "unknown"),
            "reason": (meta or {}).get(QUARANTINE_REASON, ""),
            "content": text or "",
        }
        for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
    ]
    return {"total": total, "chunks": chunks}


def get_full_document_content(document_source: str) -> Optional[str]:
    """
    Retrieve the full content of a document from the vectorstore by its source path.
    This function works with the local Chroma vector store.
    """
    try:
        return get_full_document_content_local(document_source)
    except Exception as e:
        print(f"Error retrieving full document: {e}")
        return None


def get_full_document_content_local(document_source: str) -> Optional[str]:
    """Retrieve full document content from local Chroma vectorstore."""
    try:
        if Chroma is None:
            raise RuntimeError("Chroma not installed")
        embeddings = _embeddings()
        vectorstore = Chroma(
            collection_name=INDEX_NAME,
            embedding_function=embeddings,
            persist_directory=VECTORDB_DIR,
        )

        # Use underlying Chroma collection to fetch all entries with matching source
        where_filter = {"source": {"$eq": document_source}}
        data = vectorstore._collection.get(where=where_filter, include=["documents", "metadatas"])  # type: ignore
        docs = data.get("documents", []) or []
        metas = data.get("metadatas", []) or []
        if not docs:
            return None

        # Build chunks with ordering if available
        chunks = []
        for content, meta in zip(docs, metas):
            page = (meta or {}).get("page", 0)
            chunk_idx = (meta or {}).get("chunk_index", 0)
            chunks.append({"content": content, "page": page, "chunk_index": chunk_idx})

        chunks.sort(key=lambda x: (x["page"], x["chunk_index"]))
        return "\n".join([c["content"] for c in chunks if c.get("content")])
    except Exception as e:
        print(f"Error retrieving from local vectorstore: {e}")
        return None


def list_document_sources() -> list:
    """
    Debug function to list all unique document sources in the vectorstore.
    """
    try:
        return list_document_sources_local()
    except Exception as e:
        print(f"Error listing document sources: {e}")
        return []


def list_document_sources_local() -> list:
    """List document sources from local Chroma vectorstore."""
    try:
        if Chroma is None:
            return []
        embeddings = _embeddings()
        vectorstore = Chroma(
            collection_name=INDEX_NAME,
            embedding_function=embeddings,
            persist_directory=VECTORDB_DIR,
        )
        # Get a sample of all metadatas to extract unique sources
        data = vectorstore._collection.get(include=["metadatas"], limit=1000)  # type: ignore
        metas = data.get("metadatas", []) or []
        sources = set()
        for m in metas:
            if isinstance(m, dict):
                sources.add(m.get("source", "unknown"))
        return list(sources)
    except Exception as e:
        print(f"Error listing from local vectorstore: {e}")
        return []


def debug_get_local_content_for_source(document_source: str) -> dict:
    """Return debug information for a given source from local Chroma."""
    try:
        if Chroma is None:
            return {"error": "Chroma not installed"}
        embeddings = _embeddings()
        vectorstore = Chroma(
            collection_name=INDEX_NAME,
            embedding_function=embeddings,
            persist_directory=VECTORDB_DIR,
        )
        where_filter = {"source": {"$eq": document_source}}
        data = vectorstore._collection.get(where=where_filter, include=["documents", "metadatas", "ids"])  # type: ignore
        docs = data.get("documents", []) or []
        metas = data.get("metadatas", []) or []
        ids = data.get("ids", []) or []
        samples = []
        for i, (doc, meta) in enumerate(zip(docs[:3], metas[:3])):
            samples.append({
                "id": ids[i] if i < len(ids) else None,
                "metadata_keys": list((meta or {}).keys()),
                "source": (meta or {}).get("source", "NO SOURCE"),
                "page_content_preview": (doc or "")[:200] + ("..." if doc and len(doc) > 200 else ""),
                "all_metadata": meta,
            })
        return {
            "searched_source": document_source,
            "matches_found": len(docs),
            "sample_matches": samples,
        }
    except Exception as e:
        return {"error": str(e)}
    