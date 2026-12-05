
import time

from src.config import TOP_K, MAX_DISTANCE, HYBRID_MAX_DISTANCE, RERANK_CANDIDATES
from src.retriever import retrieve_relevant_chunks
from src.reranker import rerank_chunks
from src.llm import (
    build_context,
    build_prompt,
    generate_answer,
    generate_answer_gemini,
    build_summary_prompt,
    build_final_review_prompt,
)


# ------------------------------------------------------------------
# Question Answering
# ------------------------------------------------------------------

def retrieve(
    question: str,
    model,
    index,
    metadata: list,
    k: int = TOP_K,
    bm25_index=None,
    reranker=None,
    rerank_candidates: int = RERANK_CANDIDATES,
) -> list:
    """
    Retrieval step on its own (semantic or hybrid, optionally reranked).
    Used by run_rag_pipeline and by retrieval-only evaluation.
    """
    if reranker is None:
        return retrieve_relevant_chunks(
            question, model, index, metadata, k=k, bm25_index=bm25_index,
        )
    candidates = retrieve_relevant_chunks(
        question, model, index, metadata,
        k=max(rerank_candidates, k), bm25_index=bm25_index,
    )
    return rerank_chunks(question, candidates, reranker, top_k=k)


def _to_sources(retrieved_chunks: list) -> list:
    return [
        {
            "source": c["source"],
            "chunk_index": c["chunk_index"],
            "score": c["score"],
            "text": c["text"],
            "retrieval_source": c.get("retrieval_source", "semantic"),
            "rerank_score": c.get("rerank_score"),
        }
        for c in retrieved_chunks
    ]


def run_retrieval_only(
    question: str,
    model,
    index,
    metadata: list,
    k: int = TOP_K,
    bm25_index=None,
    reranker=None,
) -> dict:
    """Same output shape as run_rag_pipeline, but skips generation (answer=None)."""
    start = time.perf_counter()
    chunks = retrieve(question, model, index, metadata, k=k,
                      bm25_index=bm25_index, reranker=reranker)
    elapsed = (time.perf_counter() - start) * 1000
    return {
        "question": question,
        "sources": _to_sources(chunks),
        "answer": None,
        "eval_meta": {
            "retrieval_time_ms": elapsed,
            "generation_time_ms": 0.0,
            "total_time_ms": elapsed,
        },
    }


def run_rag_pipeline(
    question: str,
    model,
    index,
    metadata: list,
    llm_pipeline: dict,
    generator: str = "local",
    k: int = TOP_K,
    max_distance: float = MAX_DISTANCE,
    bm25_index=None,
    reranker=None,
) -> dict:

    total_start = time.perf_counter()


    effective_max_distance = (
        HYBRID_MAX_DISTANCE if bm25_index is not None else max_distance
    )

    # ---- Retrieval (+ optional reranking) ----
    retrieval_start = time.perf_counter()
    retrieved_chunks = retrieve(
        question, model, index, metadata, k=k,
        bm25_index=bm25_index, reranker=reranker,
    )
    retrieval_time_ms = (time.perf_counter() - retrieval_start) * 1000

    sources = _to_sources(retrieved_chunks)

    def _gate_response(answer: str) -> dict:
        """Return a blocked response with partial eval_meta."""
        return {
            "question": question,
            "sources": sources,
            "answer": answer,
            "eval_meta": {
                "retrieval_time_ms": retrieval_time_ms,
                "generation_time_ms": 0.0,
                "total_time_ms": (time.perf_counter() - total_start) * 1000,
                "prompt_length": 0,
                "context_length": 0,
                "generator": generator,
                "reranked": reranker is not None,
            },
        }

    if not retrieved_chunks:
        return _gate_response(
            "The information was not found in the retrieved documents."
        )

    best_score = min(c["score"] for c in retrieved_chunks)
    if best_score > effective_max_distance:
        return _gate_response(
            "The information was not found in the retrieved documents."
        )

    # ---- Prompt construction ----
    context = build_context(retrieved_chunks)
    prompt = build_prompt(context, question)

    # ---- Generation (timed) ----
    generation_start = time.perf_counter()
    if generator == "gemini":
        answer = generate_answer_gemini(prompt)
    else:
        answer = generate_answer(prompt, llm_pipeline)
    generation_time_ms = (time.perf_counter() - generation_start) * 1000

    total_time_ms = (time.perf_counter() - total_start) * 1000

    return {
        "question": question,
        "sources": sources,
        "answer": answer,
        "eval_meta": {
            "retrieval_time_ms": retrieval_time_ms,
            "generation_time_ms": generation_time_ms,
            "total_time_ms": total_time_ms,
            "prompt_length": len(prompt),
            "context_length": len(context),
            "generator": generator,
            "reranked": reranker is not None,
        },
    }


# ------------------------------------------------------------------
# Literature Review 
# ------------------------------------------------------------------

_MAX_CHARS_PER_DOCUMENT = 30_000

_SECTION_KEYS = [
    "Executive Summary",
    "Key Findings",
    "Important Biomarkers / Concepts",
    "Limitations",
    "Conclusion",
]


def _prepare_document_text(chunks: list, max_chars: int = _MAX_CHARS_PER_DOCUMENT) -> str:
    sampled = chunks[::2] if len(chunks) > 6 else chunks
    text = "\n\n".join(chunk["text"] for chunk in sampled)
    return text[:max_chars]


def _normalize_heading(line: str) -> str:
    text = line.strip()
    text = text.lstrip("#").strip()
    text = text.strip("*").strip()
    text = text.rstrip(":").strip()
    return text


def _parse_sections(review_text: str, section_keys: list) -> dict:
    sections = {k: "" for k in section_keys}
    current_key = None
    buffer = []

    for line in review_text.splitlines():
        normalized = _normalize_heading(line)
        matched = next(
            (k for k in section_keys if k.lower() == normalized.lower()),
            None,
        )
        if matched:
            if current_key is not None:
                sections[current_key] = "\n".join(buffer).strip()
            current_key = matched
            buffer = []
        elif current_key is not None:
            buffer.append(line)

    if current_key is not None:
        sections[current_key] = "\n".join(buffer).strip()

    if all(not v.strip() for v in sections.values()):
        sections[section_keys[0]] = review_text.strip()

    return sections


def _summarize_document(source_name: str, chunks: list) -> str:
    text = _prepare_document_text(chunks)
    prompt = build_summary_prompt(text)
    return generate_answer_gemini(prompt)


def generate_literature_review(
    chunk_metadata: list,
    llm_pipeline: dict,
) -> dict:
    if not chunk_metadata:
        return {k: "No documents have been uploaded yet." for k in _SECTION_KEYS}

    chunks_by_source: dict = {}
    for chunk in chunk_metadata:
        chunks_by_source.setdefault(chunk["source"], []).append(chunk)

    document_summaries = [
        f"Document: {source}\n{_summarize_document(source, chunks)}"
        for source, chunks in chunks_by_source.items()
    ]

    review_text = generate_answer_gemini(
        build_final_review_prompt("\n\n".join(document_summaries))
    )

    return _parse_sections(review_text, _SECTION_KEYS)