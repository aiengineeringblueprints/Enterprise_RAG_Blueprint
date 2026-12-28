# Reranking

A cross-encoder reads the question and one candidate chunk together and scores how well they match. It is more precise than the vector or BM25 ranking, but slower, so it only re-sorts a candidate pool.

Off by default. With `RETRIEVER_RERANKER_MODEL` set, the configured search (similarity or hybrid, including the role filter) fetches the candidate pool, the cross-encoder re-sorts it and the best documents go to the model. Settings are read per request. On the MCP path the document access policy also runs on the candidates, before the cross-encoder sees them.

| Variable | Default | Meaning |
|---|---|---|
| `RETRIEVER_RERANKER_MODEL` | empty (off) | Hugging Face cross-encoder, optionally `name@revision` to pin the weights |
| `RETRIEVER_RERANKER_POOL_SIZE` | `50` | Candidates retrieved for the reranker |
| `RETRIEVER_RERANKER_TOP_K` | `RETRIEVER_TOP_K` | Documents kept after reranking; at most the pool size |

Example (Apache-2.0 weights): `Qwen/Qwen3-Reranker-0.6B`. Check the licence of any model before using it.

## Installation

Needs `chain/requirements-reranker.txt` (sentence-transformers and torch), imported only when reranking is on:

- locally: `pip install -r chain/requirements-reranker.txt`
- Docker: `docker compose build --build-arg INSTALL_RERANKER=true chain`

The model is downloaded on first use. A GPU is used when available.

## Errors

- Invalid settings, an unknown model or a missing dependency stop the service at startup, and fail the request if set later.
- An error while scoring falls back to the retrieval order. It is logged as `reranker_fallback` with a running count.

## Latency

Each request logs `reranker model=… pool=… final=… seconds=…`. When reranking ran, the `/call_llm` response has a `reranker` field with `model`, `pool_size`, `final_size`, `seconds` and `fallback`. On the legacy path the chain retrieves twice per question (sources and prompt context); scores are reused within the request, so the model runs once.

## Tests

`chain/tests/test_reranker.py` runs against a real on-disk Chroma collection with a fake cross-encoder.
