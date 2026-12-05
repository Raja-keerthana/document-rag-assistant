"""
End-to-end: real FAISS + BM25 indexes and the real pipeline, with a
tiny deterministic embedding model standing in for BGE.
"""
import zlib

import numpy as np

from src.vector_store import build_faiss_index, build_metadata_store, build_bm25_index
from src.pipeline import run_rag_pipeline, run_retrieval_only
from src.rag_eval import validate_eval_set, run_evaluation, summarize


class HashEmbedder:
    """Bag-of-words hashed into 256 dims, L2-normalised."""
    dim = 256

    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for w in t.lower().split():
                out[r, zlib.crc32(w.strip(".,?").encode()) % self.dim] += 1
            n = np.linalg.norm(out[r])
            if n:
                out[r] /= n
        return out


class KeywordReranker:
    """Scores a pair by word overlap; enough to check reranking is wired in."""
    def predict(self, pairs):
        return [len(set(q.lower().split()) & set(t.lower().split())) for q, t in pairs]


CHUNKS = [
    {"source": "onc.pdf", "chunk_index": 0, "text": "HER2 overexpression is a key biomarker in breast cancer."},
    {"source": "onc.pdf", "chunk_index": 1, "text": "Ki-67 measures tumour proliferation rate."},
    {"source": "cardio.pdf", "chunk_index": 0, "text": "Troponin is the main biomarker for myocardial infarction."},
    {"source": "cardio.pdf", "chunk_index": 1, "text": "Statins lower LDL cholesterol levels."},
]


def _setup():
    emb = HashEmbedder()
    index = build_faiss_index(emb.encode([c["text"] for c in CHUNKS]))
    return emb, index, build_metadata_store(CHUNKS), build_bm25_index(CHUNKS)


def test_pipeline_runs_with_and_without_reranker():
    emb, index, meta, bm25 = _setup()
    q = "Which biomarker is used for myocardial infarction?"
    plain = run_rag_pipeline(q, emb, index, meta, {}, bm25_index=bm25, k=2)
    rer = run_rag_pipeline(q, emb, index, meta, {}, bm25_index=bm25, k=2, reranker=KeywordReranker())
    assert rer["sources"][0]["source"] == "cardio.pdf"
    assert rer["sources"][0]["rerank_score"] is not None
    assert rer["eval_meta"]["reranked"] and not plain["eval_meta"]["reranked"]


def test_full_eval_loop_across_configs():
    emb, index, meta, bm25 = _setup()
    eval_set = validate_eval_set([
        {"id": "1", "question": "What is the biomarker for myocardial infarction?",
         "reference_answer": "Troponin", "relevant_chunks": [["cardio.pdf", 0]]},
        {"id": "2", "question": "What does Ki-67 measure?",
         "reference_answer": "Tumour proliferation rate", "relevant_chunks": [["onc.pdf", 1]]},
    ])
    rows = []
    for name, b, r in [("semantic", None, None), ("hybrid", bm25, None),
                       ("hybrid_rerank", bm25, KeywordReranker())]:
        rows += run_evaluation(
            eval_set,
            lambda q, b=b, r=r: run_retrieval_only(q, emb, index, meta, k=2, bm25_index=b, reranker=r),
            name, 2, embed_model=emb,
        )
        rows += run_evaluation(
            eval_set,
            lambda q, b=b, r=r: run_rag_pipeline(q, emb, index, meta, {}, k=2, bm25_index=b, reranker=r),
            name + "_full", 2, embed_model=emb,
            judge_fn=lambda p: '{"claims_total": 2, "claims_supported": 2, "correctness": 4, "relevance": 5}',
        )
    s = summarize(rows).set_index("config")
    assert set(s.index) == {"semantic", "hybrid", "hybrid_rerank",
                            "semantic_full", "hybrid_full", "hybrid_rerank_full"}
    assert s.loc["hybrid_rerank", "hit_at_k"] == 1.0
    assert s["n_errors"].sum() == 0
    full = s.loc["hybrid_full"]
    assert 0 <= full["token_f1"] <= 1 and full["semantic_similarity"] is not None
