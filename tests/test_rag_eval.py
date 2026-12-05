import json
import math

import numpy as np
import pytest

from src.rag_eval import (
    content_tokens, token_f1, is_refusal, context_recall_lexical,
    retrieval_metrics, parse_judge_output, validate_eval_set,
    evaluate_one, run_evaluation, summarize, to_markdown_report,
)
from src.testset_generator import generate_eval_set


def chunk(source, idx, text="x"):
    return {"source": source, "chunk_index": idx, "text": text, "score": 0.1}


# ---------------- text metrics ----------------

def test_token_f1_identical_and_disjoint():
    assert token_f1("HER2 and Ki-67", "HER2 and Ki-67") == pytest.approx(1.0)
    assert token_f1("apples", "oranges") == 0.0
    assert token_f1("", "anything") == 0.0


def test_token_f1_partial():
    # pred tokens: her2, er ; ref: her2, pr  -> P=0.5 R=0.5 F1=0.5
    assert token_f1("HER2 ER", "HER2 PR") == pytest.approx(0.5)


def test_stopwords_removed():
    assert content_tokens("The role of HER2 in the tumour") == ["role", "her2", "tumour"]


def test_refusal_detection():
    assert is_refusal("The information was not found in the retrieved documents.")
    assert not is_refusal("HER2 is overexpressed in 20% of cases.")


def test_context_recall():
    assert context_recall_lexical("HER2 Ki-67", ["HER2 was measured", "and Ki 67"]) == pytest.approx(1.0)
    assert context_recall_lexical("HER2 BRCA1", ["only HER2 here"]) == pytest.approx(0.5)
    assert context_recall_lexical("", ["x"]) is None


# ---------------- retrieval metrics ----------------

def test_chunk_level_metrics():
    item = {"relevant_chunks": [["a.pdf", 3], ["a.pdf", 7]]}
    retrieved = [chunk("b.pdf", 1), chunk("a.pdf", 3), chunk("a.pdf", 5)]
    m = retrieval_metrics(retrieved, item, k=3)
    assert m["label_level"] == "chunk"
    assert m["hit_at_k"] == 1.0
    assert m["precision_at_k"] == pytest.approx(1 / 3)
    assert m["recall_at_k"] == pytest.approx(0.5)
    assert m["mrr"] == pytest.approx(0.5)
    expected_ndcg = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert m["ndcg_at_k"] == pytest.approx(expected_ndcg)


def test_source_level_metrics_and_miss():
    item = {"relevant_sources": ["a.pdf"]}
    hit = retrieval_metrics([chunk("a.pdf", 0), chunk("a.pdf", 1)], item, k=5)
    assert hit["hit_at_k"] == 1.0 and hit["recall_at_k"] == 1.0 and hit["ndcg_at_k"] == pytest.approx(1.0)
    miss = retrieval_metrics([chunk("b.pdf", 0)], item, k=5)
    assert miss["hit_at_k"] == 0.0 and miss["mrr"] == 0.0 and miss["ndcg_at_k"] == 0.0


def test_no_labels_gives_none():
    assert retrieval_metrics([chunk("a.pdf", 0)], {}, k=5)["hit_at_k"] is None


def test_k_truncates():
    item = {"relevant_chunks": [["a.pdf", 9]]}
    retrieved = [chunk("b.pdf", i) for i in range(5)] + [chunk("a.pdf", 9)]
    assert retrieval_metrics(retrieved, item, k=5)["hit_at_k"] == 0.0
    assert retrieval_metrics(retrieved, item, k=6)["hit_at_k"] == 1.0


# ---------------- judge parsing ----------------

def test_parse_judge_output():
    text = '```json\n{"claims_total": 4, "claims_supported": 3, "correctness": 5, "relevance": 3, "reason": "ok"}\n```'
    out = parse_judge_output(text)
    assert out["faithfulness"] == pytest.approx(0.75)
    assert out["correctness"] == pytest.approx(1.0)
    assert out["relevance"] == pytest.approx(0.5)


def test_parse_judge_garbage():
    out = parse_judge_output("Gemini Error: quota")
    assert out["faithfulness"] is None and "Unparseable" in out["judge_reason"]


# ---------------- eval set ----------------

def test_validate_eval_set_rules():
    with pytest.raises(ValueError):
        validate_eval_set([])
    with pytest.raises(ValueError):
        validate_eval_set([{"question": "q", "answerable": True}])  # no reference
    items = validate_eval_set([{"question": " q ", "answerable": False}])
    assert items[0]["id"] == "q1" and items[0]["question"] == "q"


def test_example_file_is_valid():
    with open("eval/eval_set.example.json") as f:
        assert len(validate_eval_set(json.load(f))) == 3


# ---------------- evaluate_one ----------------

def _result(answer, sources):
    return {"answer": answer, "sources": sources,
            "eval_meta": {"total_time_ms": 10.0, "retrieval_time_ms": 4.0}}


def test_unanswerable_refusal_scoring():
    item = validate_eval_set([{"id": "n", "question": "q", "answerable": False}])[0]
    good = evaluate_one(item, _result("Not found in the documents.", []), 5, "c")
    bad = evaluate_one(item, _result("It is 42.", []), 5, "c")
    assert good["correct_refusal"] == 1.0 and bad["correct_refusal"] == 0.0
    assert good["hit_at_k"] is None


def test_false_refusal_and_judge_skip():
    item = validate_eval_set([{"question": "q", "reference_answer": "HER2",
                               "relevant_sources": ["a.pdf"]}])[0]
    calls = []
    row = evaluate_one(item, _result("Not found.", [chunk("a.pdf", 0, "HER2")]), 5, "c",
                       judge_fn=lambda p: calls.append(p) or "{}")
    assert row["false_refusal"] == 1.0 and row["correctness"] == 0.0
    assert calls == []  # judge not called for refusals


def test_generation_error_is_flagged():
    item = validate_eval_set([{"question": "q", "reference_answer": "x"}])[0]
    row = evaluate_one(item, _result("Gemini Error: 429", []), 5, "c")
    assert row["error"].startswith("Gemini Error") and row["token_f1"] is None


def test_retrieval_only_rows():
    item = validate_eval_set([{"question": "q", "reference_answer": "HER2",
                               "relevant_sources": ["a.pdf"]}])[0]
    row = evaluate_one(item, _result(None, [chunk("a.pdf", 0, "HER2 text")]), 5, "c")
    assert row["hit_at_k"] == 1.0 and row["context_recall"] == 1.0 and row["token_f1"] is None


def test_summarize_and_report():
    items = validate_eval_set([
        {"id": "a", "question": "q1", "reference_answer": "HER2", "relevant_sources": ["a.pdf"]},
        {"id": "b", "question": "q2", "answerable": False},
    ])
    answers = {"q1": _result("HER2", [chunk("a.pdf", 0, "HER2")]),
               "q2": _result("not found", [])}
    rows = run_evaluation(items, lambda q: answers[q], "hybrid", 5)
    rows += run_evaluation(items, lambda q: (_ for _ in ()).throw(RuntimeError("boom")), "broken", 5)
    s = summarize(rows)
    h = s[s.config == "hybrid"].iloc[0]
    assert h["hit_at_k"] == 1.0 and h["token_f1"] == 1.0 and h["correct_refusal"] == 1.0
    b = s[s.config == "broken"].iloc[0]
    assert b["n_errors"] == 2
    md = to_markdown_report(s, {"Questions": 2})
    assert "| hybrid |" in md and "Hit@k" in md


# ---------------- test-set generator ----------------

def test_generate_eval_set_with_fake_llm():
    metadata = [{"source": f"p{s}.pdf", "chunk_index": i, "text": "word " * 120}
                for s in range(2) for i in range(5)]
    calls = {"n": 0}

    def fake_llm(prompt):
        calls["n"] += 1
        if "NOT contained" in prompt:
            return '["Q neg 1?", "Q neg 2?"]'
        if calls["n"] == 2:
            return '{"skip": true}'
        return '{"question": "Q%d?", "answer": "A%d"}' % (calls["n"], calls["n"])

    items = generate_eval_set(metadata, fake_llm, n_questions=4, n_unanswerable=3)
    pos = [i for i in items if i["answerable"]]
    neg = [i for i in items if not i["answerable"]]
    assert len(pos) == 4 and len(neg) == 3          # 3rd negative from fallback list
    assert {i["relevant_sources"][0] for i in pos} == {"p0.pdf", "p1.pdf"}
    assert validate_eval_set(items)
