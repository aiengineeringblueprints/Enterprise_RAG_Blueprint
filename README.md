# Enterprise RAG Blueprint
Presenting an AI engineering blueprint for on-premises enterprise RAG solutions. The blueprint includes an end-to-end reference architecture based on the 4+1 architectural view model, a reference application, and best practices for tooling, development, and deployment pipelines.

## Associated paper
[AI Engineering Blueprint for On-Premises Retrieval-Augmented Generation Systems](publication/AI%20Engineering%20Blueprint%20for%20On-Premises%20Retrieval-Augmented%20Generation%20Systems%20-%20Weeger.pdf) — accepted at the ICSA 2026 Poster Track

## Quick Start
To try the RAG Reference Application, fork and clone the repository 

Rename the ```example.env``` to ```.env``` and add the Base URL, API Key and Model name for your LLM. Note: The call to the LLM is executed using an OpenAI-compatible API (https://platform.openai.com/docs/api-reference/chat/create) which calls ```[baseurl]/chat/completions```.

Requests are sent with `temperature=0` by default. Set `LLM_TEMPERATURE` in `.env` to use another value, or leave it empty (`LLM_TEMPERATURE=`) to omit the parameter for models that reject it (for example, newer Anthropic models via their OpenAI-compatible endpoint). Otherwise every LLM call fails, including the input guardrail check.

then run 
```
docker compose up --build
```

All containers will be built or downloaded and started on your local machine. 

The first start will take some time due to the building of the containers and pulling the embedding model for the ollama container.

Document storage uses the MinIO image `cgr.dev/chainguard/minio`, because `minio/minio` is no longer available on Docker Hub. It is a drop-in replacement with the same command, credentials and `minio_data` volume. The image contains no `curl`, so its health check uses `mc ready local`.

The Frontend is accessable via 
```
http://0.0.0.0:8501/
```

At the first login, an admin user needs to be created. You can then create more users or just login with the admin user and password.
Once logged in you can try the App by uploading documents in the upload documents tab and chat with these documents in the chat tab.

Note: Since this is a development example, the reasoning of the model is shown in the output. This can be changed ...

## Run services or tests locally
To run the services or the pytests locally, the dependencies from ```loader/requirements.txt``` and ```chain/requirements``` (for running the frontend locally also ```frontend/requirements.txt```) need to be installed as well as the ```./requirements-test.txt```  

## Deployment
Deployment is configured using GitHub Actions and a CI/CD pipeline. You can find this pipeline and the documentation in ./github/workflows and in the repo at GitHub Actions.

## Architecture
The architecture design can be found in the associated paper of this repository. The diagrams can be found in the folder architecture.

## Optional MCP integration

The chain service can connect to MCP servers over Streamable HTTP or stdio and use approved tools and resources alongside document retrieval. MCP is disabled by default. See [MCP setup, architecture, and research notes](docs/mcp.md) for the demo Compose profile, configuration, identity boundary, and tests.

## Optional hybrid retrieval

Retrieval is dense vector similarity by default. `RETRIEVER_SEARCH_TYPE=hybrid` adds BM25 keyword search and fuses both rankings, which helps with exact terms such as error codes or product numbers. See [hybrid retrieval](docs/hybrid-retrieval.md).

## Optional reranking

`RETRIEVER_RERANKER_MODEL` enables a cross-encoder that re-sorts a larger candidate pool before the documents reach the model. It is off by default and needs an optional dependency.

| Variable | Default | Meaning |
|---|---|---|
| `RETRIEVER_RERANKER_MODEL` | empty (off) | Hugging Face cross-encoder, optionally `name@revision` to pin the weights |
| `RETRIEVER_RERANKER_POOL_SIZE` | `50` | Candidates retrieved for the reranker |
| `RETRIEVER_RERANKER_TOP_K` | `RETRIEVER_TOP_K` | Documents kept after reranking; at most the pool size |

See [reranking](docs/reranker.md).

## Optional ingestion gate

`INGESTION_GATE_ENABLED=true` makes the loader check each new chunk against similar stored chunks. Chunks that contradict existing content (different numbers or negation) are quarantined, so the retriever never returns them, or rejected. Re-uploading an identical document stores nothing twice. Decisions, reasons and cost appear in the upload job status. The gate is off by default.

| Variable | Default | Meaning |
|---|---|---|
| `INGESTION_GATE_ENABLED` | `false` | Turn the gate on |
| `INGESTION_GATE_SIMILARITY_THRESHOLD` | `0.9` | Cosine similarity above which stored chunks are checked for a conflict |
| `INGESTION_GATE_NEIGHBORS` | `5` | Stored chunks compared per new chunk |
| `INGESTION_GATE_CONFLICT_RULE` | `numeric_or_negation` | `numeric`, `negation`, `numeric_or_negation`, `any_difference` |
| `INGESTION_GATE_CONFLICT_ACTION` | `quarantine` | `quarantine` or `reject` |
| `INGESTION_GATE_MODE` | `deterministic` | `deterministic` or `llm` |
| `INGESTION_GATE_LLM_MODEL` | (empty) | Ollama chat model, required for `llm` mode |

See [ingestion gate](docs/ingestion-gate.md) for the decision rule, its limits, the quarantine review endpoints and the contamination measurement.

## Open Topics
- Automated naming of chats 
