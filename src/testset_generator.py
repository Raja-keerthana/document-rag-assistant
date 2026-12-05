"""
Synthetic evaluation-set generator.

Hand-labelling 50+ questions is slow, so this module bootstraps a test
set from your own indexed chunks:

- Answerable questions: pick chunks spread across all PDFs, ask the LLM
  to write one question answerable ONLY from that chunk, plus a short
  reference answer. The source chunk becomes the ground-truth label.
- Unanswerable questions: ask the LLM for on-topic questions that the
  documents do NOT answer, to test that the system refuses instead of
  hallucinating.

Always skim the generated file and delete weak items before reporting
numbers - synthetic sets are a starting point, not gospel.
"""

from __future__ import annotations

import json
import random
import re
from typing import Callable, Optional


QUESTION_PROMPT = """You are building a test set for a document question-answering system.

Read the passage and write ONE specific, factual question that can be answered
using ONLY this passage, plus a short reference answer (1-2 sentences).

Rules:
- The question must make sense on its own, without saying "the passage" or "this study".
- Prefer concrete facts: findings, numbers, methods, biomarkers, definitions.
- If the passage is mostly references, author lists, headers or garbled text,
  return {{"skip": true}}.

Return ONLY JSON, no markdown:
{{"question": "...", "answer": "..."}}

PASSAGE:
{passage}"""


UNANSWERABLE_PROMPT = """You are building a test set for a document question-answering system.

Below are short excerpts that summarise what the indexed documents cover.
Write {n} questions that sound related to the same field but whose answers
are clearly NOT contained in these documents (e.g. different diseases, drugs,
years, or details the documents never discuss).

Return ONLY a JSON list of strings, no markdown.

EXCERPTS:
{excerpts}"""


FALLBACK_UNANSWERABLE = [
    "What was the stock price of the company that funded this research in 2019?",
    "Who won the Nobel Prize in Literature in 2015?",
    "What is the recommended dose of paracetamol for a 2-year-old child?",
    "Which football club won the 2018 UEFA Champions League?",
    "What is the boiling point of mercury in Fahrenheit?",
]


def _parse_json(text: str):
    if not text:
        return None
    match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def _sample_chunks(metadata: list, n: int, min_chars: int, seed: int) -> list:
    """Round-robin across sources so every PDF is represented."""
    rng = random.Random(seed)
    by_source: dict = {}
    for chunk in metadata:
        if len(chunk["text"].strip()) >= min_chars:
            by_source.setdefault(chunk["source"], []).append(chunk)
    for pool in by_source.values():
        rng.shuffle(pool)

    picked, cursor = [], 0
    while len(picked) < n:
        took = False
        for pool in by_source.values():
            if cursor < len(pool) and len(picked) < n:
                picked.append(pool[cursor])
                took = True
        if not took:
            break
        cursor += 1
    return picked


def generate_eval_set(
    metadata: list,
    llm_fn: Callable[[str], str],
    n_questions: int = 20,
    n_unanswerable: int = 5,
    min_chars: int = 400,
    seed: int = 42,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> list:
    """
    Build an evaluation set from indexed chunk metadata.

    `llm_fn` takes a prompt and returns text (e.g. generate_answer_gemini).
    Oversamples chunks by 50% because some get skipped.
    """
    candidates = _sample_chunks(metadata, int(n_questions * 1.5) + 2, min_chars, seed)
    items: list = []
    total_steps = len(candidates) + (1 if n_unanswerable else 0)

    for step, chunk in enumerate(candidates, start=1):
        if len(items) >= n_questions:
            break
        data = _parse_json(llm_fn(QUESTION_PROMPT.format(passage=chunk["text"][:2500])))
        if progress_cb:
            progress_cb(step, total_steps)
        if not isinstance(data, dict) or data.get("skip"):
            continue
        q, a = str(data.get("question", "")).strip(), str(data.get("answer", "")).strip()
        if not q or not a:
            continue
        items.append({
            "id": f"syn{len(items) + 1}",
            "question": q,
            "reference_answer": a,
            "relevant_sources": [chunk["source"]],
            "relevant_chunks": [[chunk["source"], int(chunk["chunk_index"])]],
            "answerable": True,
            "origin": "synthetic",
        })

    if n_unanswerable:
        excerpts = "\n---\n".join(c["text"][:300] for c in candidates[:8])
        data = _parse_json(llm_fn(UNANSWERABLE_PROMPT.format(n=n_unanswerable, excerpts=excerpts)))
        questions = [str(q).strip() for q in data if str(q).strip()] if isinstance(data, list) else []
        if len(questions) < n_unanswerable:
            questions += FALLBACK_UNANSWERABLE[: n_unanswerable - len(questions)]
        for i, q in enumerate(questions[:n_unanswerable], start=1):
            items.append({
                "id": f"neg{i}",
                "question": q,
                "reference_answer": "",
                "relevant_sources": [],
                "relevant_chunks": [],
                "answerable": False,
                "origin": "synthetic",
            })
        if progress_cb:
            progress_cb(total_steps, total_steps)

    return items
