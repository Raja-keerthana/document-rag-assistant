from src.config import RERANKER_MODEL_NAME


def load_reranker(model_name: str = RERANKER_MODEL_NAME):
    """Loads a CrossEncoder reranker (imported lazily so the app starts fast)."""
    from sentence_transformers.cross_encoder import CrossEncoder
    return CrossEncoder(model_name)


def rerank_chunks(
    question: str,
    chunks: list,
    reranker,
    top_k: int,
) -> list:
    """
    Re-scores (question, chunk) pairs with a CrossEncoder and keeps the
    best `top_k`. The original retrieval score is kept in "score" (so the
    relevance gate still works); the CrossEncoder score goes in
    "rerank_score".
    """
    if not chunks:
        return chunks

    pairs = [(question, chunk["text"]) for chunk in chunks]
    ce_scores = reranker.predict(pairs)

    ranked = sorted(
        zip(ce_scores, chunks),
        key=lambda x: float(x[0]),
        reverse=True,
    )

    out = []
    for score, chunk in ranked[:top_k]:
        chunk = dict(chunk)
        chunk["rerank_score"] = float(score)
        out.append(chunk)
    return out
