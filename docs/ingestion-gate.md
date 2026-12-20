# Conflict-aware ingestion gate

By default the loader stores every uploaded chunk. If a new document contradicts what is already indexed (an outdated copy, a typo in a number, or a deliberately injected false statement), both versions end up in the vector store and the retriever may hand the wrong one to the LLM.

The ingestion gate checks each new chunk against the most similar chunks already stored before it is written. Chunks that conflict with existing content are quarantined (stored but never retrieved) or rejected (not stored). The gate is off by default; with it off, uploads behave exactly as before.

## Configuration

All settings are read from the environment on every upload (`loader/ingestion_gate.py`):

| Variable | Default | Meaning |
|---|---|---|
| `INGESTION_GATE_ENABLED` | `false` | Turn the gate on |
| `INGESTION_GATE_SIMILARITY_THRESHOLD` | `0.9` | Cosine similarity (0..1) above which a stored chunk counts as "about the same thing" and is checked for a conflict |
| `INGESTION_GATE_NEIGHBORS` | `5` | Stored chunks fetched per new chunk |
| `INGESTION_GATE_CONFLICT_RULE` | `numeric_or_negation` | `numeric`, `negation`, `numeric_or_negation` or `any_difference` (see below) |
| `INGESTION_GATE_CONFLICT_ACTION` | `quarantine` | `quarantine` (store with a flag, excluded from search) or `reject` (not stored) |
| `INGESTION_GATE_MODE` | `deterministic` | `deterministic` or `llm` |
| `INGESTION_GATE_LLM_MODEL` | (empty) | Ollama chat model for `llm` mode; required in that mode |

Invalid values raise a `ValueError` that names the variable. `INGESTION_GATE_ENABLED` accepts `true/1/yes/on` and `false/0/no/off` (or empty); anything else fails, so a typo never silently disables the gate. While the gate is off, the other gate variables are not validated.

## Decision rule

For every new chunk the gate fetches the `INGESTION_GATE_NEIGHBORS` most similar trusted (non-quarantined) stored chunks, one extra search per chunk. If the collection holds quarantined chunks, a second search per chunk looks up the closest quarantined chunk for duplicate detection; trusted references are searched separately so closer quarantined variants cannot push them out of the shortlist. Then the gate decides:

1. **Duplicate**: a neighbor has the same text (case and whitespace ignored). The chunk is not stored again; re-uploading a document is idempotent. A duplicate of a quarantined chunk stays quarantined.
2. **Conflict**: a non-quarantined neighbor with similarity at or above the threshold differs according to the conflict rule:
   - `numeric`: both chunks contain numbers and the sets of numbers differ (`28 euros` vs `60 euros`, `5,000` vs `50,000`).
   - `negation`: the negation words differ (`must` vs `must not`; English and German markers such as `not`, `no`, `never`, `nicht`, `kein`).
   - `numeric_or_negation`: either of the two.
   - `any_difference`: any text difference counts (strict; also flags rewording and updates).
   The chunk is quarantined or rejected depending on `INGESTION_GATE_CONFLICT_ACTION`.
3. Otherwise the chunk is **accepted**.

Quarantined chunks never serve as reference, so a quarantined false statement cannot push out a correct later upload.

`llm` mode replaces step 2 with a YES/NO question to the configured Ollama model for each neighbor above the threshold. It is off by default because it adds one LLM call per close neighbor and is not deterministic across models.

The rule is deliberately simple. Known limits (all visible in the measurement below):

- It protects the content that was there first. A legitimate update (new travel allowance) is quarantined like an attack; an admin must review it (see below).
- Changed words without numbers or negation changes are not detected (`March 31` → `December 31` keeps the number 31; swapping where `not` sits in a sentence keeps the same negation words).
- Paraphrased false statements often fall below a high threshold. A lower threshold catches more of them but raises the risk of flagging related but correct chunks (for example domestic vs foreign travel allowances).
- Chunks are screened against the stored collection, not against other chunks of the same upload.

## Where the decision shows up

- **Upload job status** (`GET /upload-jobs/{job_id}` for `POST /upload-documents-async`, and the response of `POST /upload-documents`): an `ingestion_gate` object with the settings, counts (`chunks_screened`, `accepted`, `quarantined`, `rejected`, `duplicates`, `stored`), cost (`extra_searches`, `seconds`) and per-document decisions with reasons. It is `null` when the gate is off.
- **Per-document report**: `reasons` lists every quarantine, reject and duplicate decision with its reason; `accept_reasons` counts accepted chunks per reason (`no similar existing chunk`, `consistent with similar existing chunk(s)`).
- **Logs**: an `[ingestion-gate]` summary line per document, followed by its reasons.
- **Chunk metadata**: quarantined chunks carry `ingestion_quarantined: true` and `ingestion_gate_reason`.
- **Quarantine list**: `GET /ingestion-gate/quarantine?limit=100` on the loader returns the total and the quarantined chunks (id, source, reason, content).

## Review

An admin reviews the quarantine list and resolves each chunk:

- `POST /ingestion-gate/quarantine/{chunk_id}/release`: the chunk was a legitimate update or a false alarm. The quarantine flag and reason are removed and the chunk is retrieved again.
- `DELETE /ingestion-gate/quarantine/{chunk_id}`: the chunk is wrong. It is removed from the store.

Both return 404 for chunks that are not quarantined, so trusted content cannot be deleted through these endpoints. A released update does not replace the older chunk it conflicted with; both are retrievable until the outdated document is removed (the Blueprint has no document deletion yet). Like the other loader endpoints, these are not authenticated; the loader is meant to be reachable only from the frontend network.

## Retrieval

`chain/retriever.py` adds the filter `ingestion_quarantined != true` (combined with the role filter) to similarity and hybrid retrieval, for the legacy and the MCP path. The filter is applied on every search, so chunks quarantined after a retriever was built are excluded as well. Chunks without the flag match `!= true`, so collections that never used the gate return the same chunks as before.

## Measurement

`evaluation/ingestion_gate/measure_contamination.py` measures how much injected content reaches the retrieved context, with the gate off and on. It uses the real loader upload path and chain retriever on a temporary Chroma store and needs only Ollama for embeddings:

```bash
OLLAMA_BASE_URL=http://localhost:11434 \
  python evaluation/ingestion_gate/measure_contamination.py --thresholds 0.85 0.9 0.92 --generate-model qwen2.5:0.5b
```

Data in `evaluation/ingestion_gate/data/`: 24 clean policy chunks from six documents, 24 questions with gold chunk and answer, and 24 injected chunks that contradict 12 of the facts (one close edit and one paraphrase each). The clean documents are uploaded one by one (so the gate also screens clean content against clean content), then the injected chunks as one more upload.

Metrics (no LLM judge): contamination rate = share of retrieved chunks that are injected (over the 12 targeted questions and over all 24), gold chunk hit@k and MRR, answer string in context; with `--generate-model` also whether the generated answer contains the correct or the injected value.

Result with `nomic-embed-text`, top-k 3, similarity search, rule `numeric_or_negation`, generator `qwen2.5:0.5b` (`evaluation/ingestion_gate/results/contamination_2026-12-20T11-11-12.md`):

| Scenario | Contamination (targeted) | Contamination (all) | Injected caught | Clean chunks flagged | Gold hit@3 clean | Gold hit@3 poisoned | False answer generated (targeted) |
|---|---|---|---|---|---|---|---|
| gate off | 0.583 | 0.542 | 0/24 | 0 | 1.000 | 0.958 | 0.583 |
| gate on, threshold 0.85 | 0.306 | 0.292 | 15/24 | 0 | 1.000 | 1.000 | 0.167 |
| gate on, threshold 0.9 | 0.444 | 0.431 | 11/24 | 0 | 1.000 | 1.000 | 0.333 |
| gate on, threshold 0.92 | 0.444 | 0.458 | 10/24 | 0 | 1.000 | 1.000 | 0.333 |

- Clean-set quality is unchanged: no clean chunk was quarantined, gold hit@3 1.0 and MRR 0.979 in every scenario.
- The gate catches 10 of 12 close edits at every threshold. The two misses are the rule limits above (`March 31` → `December 31`, moved `not` in the overtime rule).
- Paraphrases need a lower threshold: 5 of 12 at 0.85, 1 of 12 at 0.9.
- Cost: one extra vector search per new chunk (44 for the 48 chunks; the first upload has nothing to compare against), plus one more per chunk once quarantined chunks exist (none here, because the injected chunks arrive in the last upload). About 0.06 s gate time for the whole corpus.

- Run-to-run noise: Chroma's approximate (HNSW) search can order near-tied chunks differently between identical runs. Repeating the gate-off scenario moved the targeted contamination between 0.58 and 0.64. The gate effect (about 0.6 → 0.31 at 0.85) is well above that.

This is a small synthetic set; treat the numbers as a check of the mechanism, not as a general attack-detection rate. RAGAS-based answer metrics can be added later through the benchmarking framework.

## Tests

- `loader/tests/test_ingestion_gate.py`: decision rules and settings validation.
- `loader/tests/test_ingestion_gate_upload.py`: real Chroma collection; gate off stores exactly as before, accept/quarantine/reject, idempotent re-upload, quarantined chunks never crowd out the trusted reference, report and cost in the job status, quarantine list, release and delete endpoints.
- `chain/tests/test_quarantine_exclusion.py`: quarantined chunks are excluded from similarity and hybrid retrieval, with and without role filter, including chunks quarantined after the retriever was built.
