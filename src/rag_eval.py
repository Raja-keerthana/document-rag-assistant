"""
RAG quality evaluation.

Scores the pipeline against a labelled evaluation set, at three levels:

1. Retrieval  - did we fetch the right chunks?
   Hit@k, Precision@k, Recall@k, MRR, nDCG@k, lexical context recall.

2. Answer     - is the answer right? (no LLM needed)
   Token F1 and embedding similarity against the reference answer.

3. LLM judge  - is the answer grounded? (optional, uses Gemini)
   Faithfulness (share of claims supported by the retrieved context),
   correctness and relevance (1-5 scores rescaled to 0-1).

Plus refusal behaviour: does the system say "not found" for
unanswerable questions, and avoid refusing answerable ones?

Evaluation set format (JSON list):
[
  {
    "id": "q1",
    "question": "Which biomarker ...?",
    "reference_answer": "HER2 ...",
    "relevant_sources": ["paper_1.pdf"],            # optional
    "relevant_chunks": [["paper_1.pdf", 12]],       # optional, more precise
    "answerable": true                               # false = expect refusal
  }
]
"""

from __future__ import annotations

import json
import math
import re
import string
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd


# ------------------------------------------------------------------
# Evaluation set I/O
# ------------------------------------------------------------------

def load_eval_set(path) -> list:
    """Load and validate an evaluation set from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    return validate_eval_set(items)


def validate_eval_set(items: list) -> list:
    """Fill defaults and check required fields. Returns a clean copy."""
    if not isinstance(items, list) or not items:
        raise ValueError("Evaluation set must be a non-empty JSON list.")

    clean = []
    for i, raw in enumerate(items):
        if not isinstance(raw, dict) or not str(raw.get("question", "")).strip():
            raise ValueError(f"Item {i} is missing a 'question'.")
        answerable = bool(raw.get("answerable", True))
        item = {
            "id": str(raw.get("id", f"q{i + 1}")),
            "question": raw["question"].strip(),
            "reference_answer": str(raw.get("reference_answer", "")).strip(),
            "relevant_sources": list(raw.get("relevant_sources", [])),
            "relevant_chunks": [
                [str(c[0]), int(c[1])] for c in raw.get("relevant_chunks", [])
            ],
            "answerable": answerable,
        }
        if answerable and not item["reference_answer"]:
            raise ValueError(f"Item '{item['id']}' is answerable but has no 'reference_answer'.")
        clean.append(item)
    return clean


def save_eval_set(items: list, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


# ------------------------------------------------------------------
# Text helpers
# ------------------------------------------------------------------

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "been", "by", "as", "at", "that",
    "this", "these", "those", "it", "its", "from", "which", "what", "who",
    "how", "why", "when", "than", "then", "has", "have", "had", "can",
    "not", "no", "but", "into", "also", "such", "their", "they", "we",
}

REFUSAL_PATTERNS = (
    "not found",
    "not present",
    "no information",
    "not mentioned",
    "not available",
    "cannot be answered",
    "can't be answered",
    "does not contain",
    "do not contain",
    "not enough information",
)

_PUNCT_TABLE = str.maketrans({c: " " for c in string.punctuation})


def normalize_text(text: str) -> str:
    text = (text or "").lower().translate(_PUNCT_TABLE)
    return " ".join(text.split())


def content_tokens(text: str) -> list:
    """Lower-cased tokens with punctuation and stopwords removed."""
    return [t for t in normalize_text(text).split() if t not in _STOPWORDS]


def is_refusal(answer: str) -> bool:
    text = (answer or "").lower()
    return any(p in text for p in REFUSAL_PATTERNS)


def is_generation_error(answer: str) -> bool:
    return (answer or "").startswith("Gemini Error")


# ------------------------------------------------------------------
# Answer metrics (no LLM)
# ------------------------------------------------------------------

def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token overlap F1 between answer and reference."""
    pred = content_tokens(prediction)
    ref = content_tokens(reference)
    if not pred or not ref:
        return 0.0
    common = Counter(pred) & Counter(ref)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def semantic_similarity(text_a: str, text_b: str, embed_model) -> Optional[float]:
    """Cosine similarity of two texts using the app's embedding model."""
    if embed_model is None or not text_a.strip() or not text_b.strip():
        return None
    vecs = np.asarray(embed_model.encode([text_a, text_b], convert_to_numpy=True), dtype=np.float32)
    a, b = vecs[0], vecs[1]
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return None
    return float(np.dot(a, b) / denom)


def context_recall_lexical(reference_answer: str, contexts: list) -> Optional[float]:
    """
    Share of the reference answer's content words that appear anywhere
    in the retrieved context. A cheap proxy for 'did retrieval bring
    back the information needed to answer?'.
    """
    ref = set(content_tokens(reference_answer))
    if not ref:
        return None
    ctx = set(content_tokens(" ".join(contexts)))
    return len(ref & ctx) / len(ref)


# ------------------------------------------------------------------
# Retrieval metrics
# ------------------------------------------------------------------

def _relevance_labels(retrieved: list, item: dict) -> tuple:
    """
    Returns (labels, level, n_relevant_total).
    labels[i] is True if retrieved[i] is relevant.
    Chunk-level labels are used when provided, else source-level.
    """
    if item.get("relevant_chunks"):
        gold = {(s, int(i)) for s, i in item["relevant_chunks"]}
        labels = [(c["source"], int(c["chunk_index"])) in gold for c in retrieved]
        return labels, "chunk", len(gold)
    if item.get("relevant_sources"):
        gold = set(item["relevant_sources"])
        labels = [c["source"] in gold for c in retrieved]
        return labels, "source", len(gold)
    return [], None, 0


def retrieval_metrics(retrieved: list, item: dict, k: int) -> dict:
    """Hit@k, Precision@k, Recall@k, MRR and nDCG@k for one question."""
    empty = {
        "label_level": None, "hit_at_k": None, "precision_at_k": None,
        "recall_at_k": None, "mrr": None, "ndcg_at_k": None,
    }
    retrieved = retrieved[:k]
    labels, level, n_total = _relevance_labels(retrieved, item)
    if level is None:
        return empty

    hit = any(labels)

    # Precision: share of retrieved chunks that are relevant.
    precision = sum(labels) / len(retrieved) if retrieved else 0.0

    # Recall: share of gold items found (count each gold item once).
    if level == "chunk":
        found = {(c["source"], int(c["chunk_index"])) for c, l in zip(retrieved, labels) if l}
    else:
        found = {c["source"] for c, l in zip(retrieved, labels) if l}
    recall = len(found) / n_total if n_total else 0.0

    # MRR: 1 / rank of first relevant chunk.
    first = next((i for i, l in enumerate(labels) if l), None)
    mrr = 1.0 / (first + 1) if first is not None else 0.0

    # nDCG with binary relevance.
    dcg = sum(1.0 / math.log2(i + 2) for i, l in enumerate(labels) if l)
    if level == "chunk":
        ideal_hits = min(n_total, k)
    else:
        # Any number of chunks from a relevant source can be relevant.
        ideal_hits = min(max(sum(labels), 1), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    ndcg = dcg / idcg if idcg else 0.0

    return {
        "label_level": level,
        "hit_at_k": float(hit),
        "precision_at_k": precision,
        "recall_at_k": recall,
        "mrr": mrr,
        "ndcg_at_k": ndcg,
    }


# ------------------------------------------------------------------
# LLM-as-judge (Gemini)
# ------------------------------------------------------------------

JUDGE_PROMPT_TEMPLATE = """You are a strict evaluator of a retrieval-augmented QA system.

QUESTION:
{question}

REFERENCE ANSWER (ground truth):
{reference}

RETRIEVED CONTEXT (the only information the system was allowed to use):
{context}

SYSTEM ANSWER:
{answer}

Tasks:
1. Break the SYSTEM ANSWER into atomic factual claims. Count how many claims
   are fully supported by the RETRIEVED CONTEXT.
2. Rate CORRECTNESS of the SYSTEM ANSWER against the REFERENCE ANSWER
   (1 = wrong, 3 = partly correct, 5 = fully correct and complete).
3. Rate RELEVANCE: does the answer address the question?
   (1 = off-topic, 5 = directly answers it).

Return ONLY a JSON object, no markdown, in exactly this form:
{{"claims_total": <int>, "claims_supported": <int>, "correctness": <1-5>, "relevance": <1-5>, "reason": "<one short sentence>"}}"""


def build_judge_prompt(question: str, reference: str, context: str, answer: str,
                       max_context_chars: int = 6000) -> str:
    return JUDGE_PROMPT_TEMPLATE.format(
        question=question,
        reference=reference or "(none provided)",
        context=context[:max_context_chars],
        answer=answer,
    )


def parse_judge_output(text: str) -> dict:
    """Parse the judge's JSON reply into 0-1 scores. Missing values -> None."""
    out = {"faithfulness": None, "correctness": None, "relevance": None, "judge_reason": None}
    if not text:
        return out
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        out["judge_reason"] = f"Unparseable judge output: {text[:120]}"
        return out
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        out["judge_reason"] = f"Unparseable judge output: {text[:120]}"
        return out

    def _scale(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        v = min(max(v, 1.0), 5.0)
        return (v - 1.0) / 4.0

    try:
        total = int(data.get("claims_total", 0))
        supported = int(data.get("claims_supported", 0))
        if total > 0:
            out["faithfulness"] = min(max(supported / total, 0.0), 1.0)
    except (TypeError, ValueError):
        pass

    out["correctness"] = _scale(data.get("correctness"))
    out["relevance"] = _scale(data.get("relevance"))
    out["judge_reason"] = data.get("reason")
    return out


def make_gemini_judge(sleep_seconds: float = 0.0) -> Callable[[str], str]:
    """Returns a judge function backed by Gemini (imported lazily)."""
    from src.llm import generate_answer_gemini

    def _judge(prompt: str) -> str:
        reply = generate_answer_gemini(prompt)
        if sleep_seconds:
            time.sleep(sleep_seconds)
        return reply

    return _judge


# ------------------------------------------------------------------
# Running an evaluation
# ------------------------------------------------------------------

@dataclass(frozen=True)
class RetrievalConfig:
    """A retrieval setup to compare (e.g. FAISS only vs hybrid vs hybrid + rerank)."""
    name: str
    use_bm25: bool
    use_reranker: bool


DEFAULT_CONFIGS = {
    "semantic": RetrievalConfig("semantic", use_bm25=False, use_reranker=False),
    "hybrid": RetrievalConfig("hybrid", use_bm25=True, use_reranker=False),
    "hybrid_rerank": RetrievalConfig("hybrid_rerank", use_bm25=True, use_reranker=True),
}


def evaluate_one(
    item: dict,
    result: dict,
    k: int,
    config_name: str,
    embed_model=None,
    judge_fn: Optional[Callable[[str], str]] = None,
) -> dict:
    """Compute every metric for one question/result pair. Returns a flat row."""
    sources = result.get("sources", [])
    answer = result.get("answer", "")
    meta = result.get("eval_meta", {})
    retrieval_only = answer is None

    row = {
        "config": config_name,
        "id": item["id"],
        "question": item["question"],
        "answerable": item["answerable"],
        "reference_answer": item["reference_answer"],
        "answer": answer,
        "retrieved": "; ".join(f"{s['source']}#{s['chunk_index']}" for s in sources[:k]),
        "retrieval_time_ms": meta.get("retrieval_time_ms"),
        "generation_time_ms": meta.get("generation_time_ms"),
        "total_time_ms": meta.get("total_time_ms"),
        "error": None,
    }

    # ---- Retrieval (answerable questions only) ----
    if item["answerable"]:
        row.update(retrieval_metrics(sources, item, k))
        row["context_recall"] = context_recall_lexical(
            item["reference_answer"], [s["text"] for s in sources[:k]]
        )
    else:
        row.update(retrieval_metrics([], {}, k))
        row["context_recall"] = None

    # Defaults for answer-level columns
    for col in ("refused", "correct_refusal", "false_refusal", "token_f1",
                "semantic_similarity", "faithfulness", "correctness",
                "relevance", "judge_reason"):
        row[col] = None

    if retrieval_only:
        return row

    if is_generation_error(answer):
        row["error"] = answer
        return row

    refused = is_refusal(answer)
    row["refused"] = refused

    if not item["answerable"]:
        row["correct_refusal"] = float(refused)
        return row

    row["false_refusal"] = float(refused)
    row["token_f1"] = token_f1(answer, item["reference_answer"])
    row["semantic_similarity"] = semantic_similarity(answer, item["reference_answer"], embed_model)

    if judge_fn is not None:
        if refused:
            # A refusal makes no claims; it is fully "faithful" but wrong.
            row.update({"faithfulness": 1.0, "correctness": 0.0, "relevance": 0.0,
                        "judge_reason": "System refused an answerable question."})
        else:
            context = "\n\n".join(
                f"[{s['source']}, chunk {s['chunk_index']}]\n{s['text']}" for s in sources[:k]
            )
            prompt = build_judge_prompt(item["question"], item["reference_answer"], context, answer)
            try:
                row.update(parse_judge_output(judge_fn(prompt)))
            except Exception as e:  # never let the judge kill a run
                row["judge_reason"] = f"Judge error: {e}"

    return row


def run_evaluation(
    eval_set: list,
    run_fn: Callable[[str], dict],
    config_name: str,
    k: int,
    embed_model=None,
    judge_fn: Optional[Callable[[str], str]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> list:
    """
    Run every question in `eval_set` through `run_fn` (question -> result
    dict shaped like run_rag_pipeline's output) and score it.
    """
    rows = []
    total = len(eval_set)
    for i, item in enumerate(eval_set):
        try:
            result = run_fn(item["question"])
            row = evaluate_one(item, result, k, config_name, embed_model, judge_fn)
        except Exception as e:
            row = {"config": config_name, "id": item["id"], "question": item["question"],
                   "answerable": item["answerable"], "error": f"Pipeline error: {e}"}
        rows.append(row)
        if progress_cb:
            progress_cb(i + 1, total)
    return rows


# ------------------------------------------------------------------
# Summaries and reports
# ------------------------------------------------------------------

SUMMARY_METRICS = [
    "hit_at_k", "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k",
    "context_recall", "token_f1", "semantic_similarity",
    "faithfulness", "correctness", "relevance",
    "correct_refusal", "false_refusal",
]

METRIC_LABELS = {
    "hit_at_k": "Hit@k",
    "precision_at_k": "Precision@k",
    "recall_at_k": "Recall@k",
    "mrr": "MRR",
    "ndcg_at_k": "nDCG@k",
    "context_recall": "Context recall",
    "token_f1": "Token F1",
    "semantic_similarity": "Semantic sim.",
    "faithfulness": "Faithfulness",
    "correctness": "Correctness",
    "relevance": "Relevance",
    "correct_refusal": "Refusal accuracy",
    "false_refusal": "False refusal rate",
}


def summarize(rows: list) -> pd.DataFrame:
    """One row per config: mean of each metric (ignoring blanks) + latency."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    for col in SUMMARY_METRICS + ["total_time_ms", "retrieval_time_ms", "error"]:
        if col not in df.columns:
            df[col] = None

    records = []
    for config, g in df.groupby("config", sort=False):
        rec = {
            "config": config,
            "n_questions": len(g),
            "n_answerable": int(g["answerable"].fillna(False).astype(bool).sum()),
            "n_errors": int(g["error"].notna().sum()),
        }
        for m in SUMMARY_METRICS:
            vals = pd.to_numeric(g[m], errors="coerce").dropna()
            rec[m] = round(float(vals.mean()), 4) if len(vals) else None
        lat = pd.to_numeric(g["total_time_ms"], errors="coerce").dropna()
        rec["latency_p50_ms"] = round(float(lat.quantile(0.5)), 1) if len(lat) else None
        rec["latency_p95_ms"] = round(float(lat.quantile(0.95)), 1) if len(lat) else None
        records.append(rec)
    return pd.DataFrame(records)


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def to_markdown_report(summary: pd.DataFrame, run_info: dict) -> str:
    """Human-readable report for the README or a portfolio write-up."""
    lines = ["# RAG Evaluation Report", ""]
    for key, value in run_info.items():
        lines.append(f"- **{key}**: {value}")
    lines.append("")

    if summary.empty:
        lines.append("_No results._")
        return "\n".join(lines)

    shown = [m for m in SUMMARY_METRICS if summary[m].notna().any()]
    header = ["Config", "N"] + [METRIC_LABELS[m] for m in shown] + ["p50 latency (ms)"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for _, r in summary.iterrows():
        cells = [r["config"], str(r["n_questions"])] + [_fmt(r[m]) for m in shown] + [_fmt(r["latency_p50_ms"])]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Metric guide",
        "- **Hit@k / Recall@k / Precision@k / MRR / nDCG@k** – did retrieval find the labelled chunks (or source PDFs), and how high did it rank them?",
        "- **Context recall** – share of the reference answer's key words present in the retrieved context.",
        "- **Token F1 / Semantic sim.** – overlap and embedding similarity between the answer and the reference.",
        "- **Faithfulness** – share of the answer's claims supported by the retrieved context (LLM judge). Low = hallucination.",
        "- **Correctness / Relevance** – LLM-judge scores, rescaled from 1–5 to 0–1.",
        "- **Refusal accuracy** – share of unanswerable questions where the system correctly said 'not found'.",
        "- **False refusal rate** – share of answerable questions it wrongly refused. Lower is better.",
    ]
    return "\n".join(lines)
