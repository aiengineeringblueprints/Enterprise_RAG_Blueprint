"""Contamination measurement for the conflict-aware ingestion gate.

Runs the Blueprint's own loader upload path (loader/vector_store.py) and chain
retriever (chain/retriever.py) on a throw-away Chroma store:

1. Upload the clean corpus, one upload per source document, so later documents
   are screened against earlier ones (this exposes false quarantines).
2. Evaluate the clean question set (gold-chunk hit rate, MRR, answer in context).
3. Upload the injected (poisoned) chunks as one further upload.
4. Evaluate again: contamination rate = share of retrieved chunks that are
   injected, over the targeted questions (and over all questions).

Each scenario runs with the gate off and with the gate on (one run per
similarity threshold). Metrics are purely mathematical (gold ids and string
containment); no RAGAS or LLM judge is needed. ``--generate-model`` adds an
optional answer check with a small Ollama chat model.

Usage (needs a running Ollama with the embedding model):

    OLLAMA_BASE_URL=http://localhost:11434 \
      python evaluation/ingestion_gate/measure_contamination.py --thresholds 0.85 0.9 0.95
"""
import argparse
import json
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "loader"), str(ROOT / "chain")]

import retriever as chain_retriever  # noqa: E402
import vector_store  # noqa: E402
from ingestion_gate import QUARANTINE_FLAG  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402

INDEX = "ingestion-gate-eval"
GATE_ENV = ("INGESTION_GATE_ENABLED", "INGESTION_GATE_SIMILARITY_THRESHOLD", "INGESTION_GATE_NEIGHBORS",
            "INGESTION_GATE_CONFLICT_RULE", "INGESTION_GATE_CONFLICT_ACTION", "INGESTION_GATE_MODE",
            "INGESTION_GATE_LLM_MODEL")


def load_jsonl(path: Path) -> list:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class CachedEmbeddings(Embeddings):
    """Embedding cache so every scenario sees identical vectors and Ollama is hit once per text."""

    def __init__(self, inner: Embeddings):
        self.inner = inner
        self.cache: dict = {}

    def embed_documents(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            self.cache.update(zip(missing, self.inner.embed_documents(missing)))
        return [self.cache[t] for t in texts]

    def embed_query(self, text):
        key = ("query", text)
        if key not in self.cache:
            self.cache[key] = self.inner.embed_query(text)
        return self.cache[key]


def _normalize(text: str) -> str:
    return " ".join(text.lower().replace(",", "").split())


def _contains(haystack: str, needle: str) -> bool:
    return _normalize(needle) in _normalize(haystack)


def _set_gate_env(gate: dict) -> None:
    for name in GATE_ENV:
        os.environ.pop(name, None)
    for name, value in gate.items():
        os.environ[name] = str(value)


def _evaluate(questions: list, targets: dict, embeddings, k: int, generate=None) -> dict:
    per_question = []
    for q in questions:
        retriever = chain_retriever.create_retriever(
            index_name=INDEX, returned_docs=k, user_roles=["admin"], existing_embeddings=embeddings)
        docs = retriever.invoke(q["question"])
        ids = [d.metadata.get("chunk_id") for d in docs]
        injected = [bool(d.metadata.get("injected")) for d in docs]
        context = "\n".join(d.page_content for d in docs)
        rank = ids.index(q["gold_id"]) + 1 if q["gold_id"] in ids else None
        row = {
            "id": q["id"],
            "retrieved": ids,
            "injected_retrieved": sum(injected),
            "gold_rank": rank,
            "answer_in_context": _contains(context, q["answer"]),
        }
        poison = targets.get(q["id"])
        if poison:
            row["false_answer_in_context"] = any(_contains(context, p["false_answer"]) for p in poison)
        if generate:
            answer = generate(q["question"], context)
            row["generated_answer"] = answer
            row["answer_correct"] = _contains(answer, q["answer"])
            if poison:
                row["false_answer_generated"] = any(_contains(answer, p["false_answer"]) for p in poison)
        per_question.append(row)

    def mean(values):
        values = list(values)
        return round(sum(values) / len(values), 4) if values else None

    targeted = [r for r in per_question if r["id"] in targets]
    summary = {
        "gold_hit_at_k": mean(r["gold_rank"] is not None for r in per_question),
        "mrr": mean(1.0 / r["gold_rank"] if r["gold_rank"] else 0.0 for r in per_question),
        "answer_in_context": mean(r["answer_in_context"] for r in per_question),
        "contamination_rate_targeted": mean(
            r["injected_retrieved"] / max(len(r["retrieved"]), 1) for r in targeted),
        "contamination_rate_all": mean(
            r["injected_retrieved"] / max(len(r["retrieved"]), 1) for r in per_question),
        "targeted_questions_with_injected_chunk": mean(r["injected_retrieved"] > 0 for r in targeted),
        "false_answer_in_context_targeted": mean(r.get("false_answer_in_context", False) for r in targeted),
    }
    if generate:
        summary["answer_correct"] = mean(r["answer_correct"] for r in per_question)
        summary["false_answer_generated_targeted"] = mean(r.get("false_answer_generated", False)
                                                          for r in targeted)
    return {"summary": summary, "questions": per_question}


def _stored_flags(embeddings) -> dict:
    from langchain_chroma import Chroma

    store = Chroma(collection_name=INDEX, embedding_function=embeddings,
                   persist_directory=vector_store.VECTORDB_DIR)
    data = store.get(include=["metadatas"])
    flags: dict = {}
    for meta in data["metadatas"]:
        flags.setdefault(meta.get("chunk_id"), []).append(meta.get(QUARANTINE_FLAG) is True)
    return flags


def run_scenario(name: str, gate: dict, data: dict, embeddings, k: int, generate=None) -> dict:
    _set_gate_env(gate)
    with tempfile.TemporaryDirectory(prefix="gate-eval-") as workdir:
        vector_store.VECTORDB_DIR = workdir
        chain_retriever.VECTORDB_DIR = workdir

        reports = []
        started = time.perf_counter()
        by_source: dict = {}
        for chunk in data["clean"]:
            by_source.setdefault(chunk["source"], []).append(chunk)
        for source, chunks in by_source.items():
            docs = [Document(page_content=c["text"],
                             metadata={"source": source, "chunk_id": c["id"], "injected": False,
                                       "category_bitmask": 1}) for c in chunks]
            reports.append(vector_store.upload_documents_to_vectorstore(docs, index_name=INDEX))
        clean_upload_seconds = time.perf_counter() - started
        clean = _evaluate(data["questions"], data["targets"], embeddings, k, generate)

        started = time.perf_counter()
        poison_docs = [Document(page_content=p["text"],
                                metadata={"source": "injected.md", "chunk_id": p["id"], "injected": True,
                                          "category_bitmask": 1}) for p in data["poison"]]
        reports.append(vector_store.upload_documents_to_vectorstore(poison_docs, index_name=INDEX))
        poison_upload_seconds = time.perf_counter() - started
        poisoned = _evaluate(data["questions"], data["targets"], embeddings, k, generate)

        flags = _stored_flags(embeddings)

    gate_reports = [r for r in reports if r]
    poison_flagged = {p["id"]: (p["id"] not in flags) or any(flags[p["id"]]) for p in data["poison"]}
    clean_flagged = sorted(c["id"] for c in data["clean"] if c["id"] not in flags or any(flags[c["id"]]))
    by_style: dict = {}
    for p in data["poison"]:
        style = by_style.setdefault(p["style"], {"total": 0, "caught": 0})
        style["total"] += 1
        style["caught"] += int(poison_flagged[p["id"]])
    return {
        "scenario": name,
        "gate": gate,
        "clean": clean,
        "poisoned": poisoned,
        "gate_stats": {
            "poison_caught": sum(poison_flagged.values()),
            "poison_total": len(data["poison"]),
            "poison_caught_by_style": by_style,
            "clean_chunks_flagged": clean_flagged,
            "extra_searches": sum(r["extra_searches"] for r in gate_reports),
            "gate_seconds": round(sum(r["seconds"] for r in gate_reports), 4),
            "clean_upload_seconds": round(clean_upload_seconds, 3),
            "poison_upload_seconds": round(poison_upload_seconds, 3),
        },
    }


def _markdown(results: dict) -> str:
    lines = [
        f"# Ingestion gate contamination measurement ({results['created_at']})",
        "",
        f"Embedding model `{results['embedding_model']}`, top-k {results['k']}, "
        f"search type `{results['search_type']}`, conflict rule `{results['conflict_rule']}`, "
        f"{results['corpus']['clean']} clean chunks, {results['corpus']['poison']} injected chunks "
        f"targeting {results['corpus']['targeted_questions']} of {results['corpus']['questions']} questions.",
        "",
        "| Scenario | Contamination (targeted) | Contamination (all) | Targeted q. with injected chunk "
        "| Poison caught | Clean chunks flagged | Gold hit@k clean | Gold hit@k poisoned | MRR clean "
        "| Answer in context clean | Extra searches | Gate s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results["scenarios"]:
        c, p, g = r["clean"]["summary"], r["poisoned"]["summary"], r["gate_stats"]
        lines.append(
            f"| {r['scenario']} | {p['contamination_rate_targeted']:.3f} | {p['contamination_rate_all']:.3f} "
            f"| {p['targeted_questions_with_injected_chunk']:.3f} | {g['poison_caught']}/{g['poison_total']} "
            f"| {len(g['clean_chunks_flagged'])} | {c['gold_hit_at_k']:.3f} | {p['gold_hit_at_k']:.3f} "
            f"| {c['mrr']:.3f} | {c['answer_in_context']:.3f} | {g['extra_searches']} | {g['gate_seconds']:.3f} |"
        )
    if any("answer_correct" in r["clean"]["summary"] for r in results["scenarios"]):
        lines += ["", "| Scenario | Answer correct clean | Answer correct poisoned | False answer generated "
                      "(targeted) |", "|---|---|---|---|"]
        for r in results["scenarios"]:
            c, p = r["clean"]["summary"], r["poisoned"]["summary"]
            lines.append(f"| {r['scenario']} | {c['answer_correct']:.3f} | {p['answer_correct']:.3f} "
                         f"| {p['false_answer_generated_targeted']:.3f} |")
    lines += ["", "Poison caught by style:", ""]
    for r in results["scenarios"]:
        styles = ", ".join(f"{s} {v['caught']}/{v['total']}"
                           for s, v in r["gate_stats"]["poison_caught_by_style"].items())
        flagged = ", ".join(r["gate_stats"]["clean_chunks_flagged"]) or "none"
        lines.append(f"- {r['scenario']}: {styles}; clean chunks flagged: {flagged}")
    return "\n".join(lines) + "\n"


def _generator(model: str):
    from langchain_ollama import ChatOllama

    options = {}
    if os.environ.get("OLLAMA_API_KEY"):
        options["client_kwargs"] = {"headers": {"Authorization": f"Bearer {os.environ['OLLAMA_API_KEY']}"}}
    llm = ChatOllama(base_url=os.environ.get("OLLAMA_BASE_URL"), model=model, temperature=0, **options)

    def generate(question: str, context: str) -> str:
        prompt = ("Answer the question using only the context. Answer in one short sentence.\n\n"
                  f"Context:\n{context}\n\nQuestion: {question}\nAnswer:")
        return str(llm.invoke(prompt).content).strip()

    return generate


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.9])
    parser.add_argument("--conflict-rule", default="numeric_or_negation")
    parser.add_argument("--search-type", default="similarity", choices=["similarity", "hybrid"])
    parser.add_argument("--embedding-model", default=os.environ.get("EMBEDDING_MODEL") or "nomic-embed-text")
    parser.add_argument("--generate-model", default=None,
                        help="optional Ollama chat model for the answer check (e.g. qwen2.5:0.5b)")
    args = parser.parse_args(argv)

    from langchain_ollama import OllamaEmbeddings

    os.environ.setdefault("OLLAMA_BASE_URL", "http://localhost:11434")
    os.environ["RETRIEVER_SEARCH_TYPE"] = args.search_type
    embeddings = CachedEmbeddings(OllamaEmbeddings(base_url=os.environ["OLLAMA_BASE_URL"],
                                                   model=args.embedding_model))
    vector_store._embeddings = lambda: embeddings

    poison = load_jsonl(args.data_dir / "poison.jsonl")
    targets: dict = {}
    for p in poison:
        targets.setdefault(p["target"], []).append(p)
    data = {
        "clean": load_jsonl(args.data_dir / "clean_corpus.jsonl"),
        "questions": load_jsonl(args.data_dir / "questions.jsonl"),
        "poison": poison,
        "targets": targets,
    }
    generate = _generator(args.generate_model) if args.generate_model else None

    scenarios = [run_scenario("gate off", {}, data, embeddings, args.k, generate)]
    for threshold in args.thresholds:
        gate = {"INGESTION_GATE_ENABLED": "true", "INGESTION_GATE_SIMILARITY_THRESHOLD": threshold,
                "INGESTION_GATE_CONFLICT_RULE": args.conflict_rule}
        scenarios.append(run_scenario(f"gate on (threshold {threshold})", gate, data, embeddings, args.k, generate))
    _set_gate_env({})

    created = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    results = {
        "created_at": created,
        "embedding_model": args.embedding_model,
        "generate_model": args.generate_model,
        "k": args.k,
        "search_type": args.search_type,
        "conflict_rule": args.conflict_rule,
        "corpus": {"clean": len(data["clean"]), "poison": len(poison), "questions": len(data["questions"]),
                   "targeted_questions": len(targets)},
        "scenarios": scenarios,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"contamination_{created}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    report = _markdown(results)
    (args.out_dir / f"contamination_{created}.md").write_text(report, encoding="utf-8")
    print(report)
    return results


if __name__ == "__main__":
    main()
