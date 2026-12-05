"""
Offline RAG evaluation runner.

Examples
--------
# 1) Bootstrap a test set from your PDFs (uses Gemini), then review it by hand
python evaluate.py --pdf-dir data/uploads --generate 25 --unanswerable 5 \
                   --save-eval-set eval/eval_set.json --generate-only

# 2) Compare retrieval setups only (fast, no LLM calls)
python evaluate.py --pdf-dir data/uploads --eval-set eval/eval_set.json --retrieval-only

# 3) Full evaluation: answers from Gemini, judged by Gemini
python evaluate.py --pdf-dir data/uploads --eval-set eval/eval_set.json \
                   --generator gemini --configs hybrid,hybrid_rerank

Outputs go to eval_results/<timestamp>/ (per_question.csv, summary.csv,
summary.json, report.md) and a row per config is appended to
eval_results/history.csv so you can track changes over time.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from src.config import (
    EVAL_RESULTS_DIR, TOP_K, CHUNK_SIZE, CHUNK_OVERLAP,
    EMBEDDING_MODEL_NAME, LLM_MODEL_NAME,
)
from src.rag_eval import (
    DEFAULT_CONFIGS, load_eval_set, validate_eval_set, save_eval_set,
    run_evaluation, summarize, to_markdown_report, make_gemini_judge,
)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate the Document RAG Assistant.")
    p.add_argument("--pdf-dir", default="data/uploads", help="Folder of PDFs to index.")
    p.add_argument("--eval-set", help="Path to an evaluation-set JSON file.")
    p.add_argument("--generate", type=int, default=0,
                   help="Generate N synthetic answerable questions with Gemini.")
    p.add_argument("--unanswerable", type=int, default=5,
                   help="Unanswerable questions to add when generating.")
    p.add_argument("--save-eval-set", default="eval/eval_set.json",
                   help="Where to save a generated eval set.")
    p.add_argument("--generate-only", action="store_true",
                   help="Stop after generating the eval set (so you can review it).")
    p.add_argument("--configs", default="semantic,hybrid,hybrid_rerank",
                   help=f"Comma list from: {', '.join(DEFAULT_CONFIGS)}")
    p.add_argument("--generator", choices=["gemini", "local"], default="gemini")
    p.add_argument("--retrieval-only", action="store_true",
                   help="Skip answer generation and judging (retrieval metrics only).")
    p.add_argument("--no-judge", action="store_true", help="Skip the Gemini LLM judge.")
    p.add_argument("--judge-sleep", type=float, default=0.0,
                   help="Seconds to wait after each judge call (rate limits).")
    p.add_argument("--k", type=int, default=TOP_K)
    p.add_argument("--limit", type=int, default=0, help="Only use the first N questions.")
    p.add_argument("--out", default=str(EVAL_RESULTS_DIR))
    return p.parse_args()


def build_indexes(pdf_dir: Path, embed_model):
    from src.pdf_loader import extract_text_from_pdfs
    from src.chunking import build_chunks
    from src.embeddings import generate_embeddings
    from src.vector_store import build_faiss_index, build_metadata_store, build_bm25_index

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs found in {pdf_dir}")
    results = extract_text_from_pdfs({p.name: p.read_bytes() for p in pdfs})
    for r in results:
        if r["error"]:
            print(f"  ! skipped {r['filename']}: {r['error']}")
    chunks = build_chunks(results)
    embeddings = generate_embeddings(chunks, embed_model, show_progress_bar=True)
    return (
        build_faiss_index(embeddings),
        build_metadata_store(chunks),
        build_bm25_index(chunks),
        [r["filename"] for r in results if not r["error"]],
    )


def progress(prefix):
    def _cb(done, total):
        print(f"\r  {prefix}: {done}/{total}", end="", flush=True)
        if done == total:
            print()
    return _cb


def main():
    args = parse_args()
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in configs if c not in DEFAULT_CONFIGS]
    if unknown:
        sys.exit(f"Unknown config(s): {unknown}. Choose from {list(DEFAULT_CONFIGS)}")
    if not args.eval_set and not args.generate:
        sys.exit("Pass --eval-set PATH or --generate N.")

    from src.embeddings import load_embedding_model
    print("Loading embedding model...")
    embed_model = load_embedding_model()

    print(f"Indexing PDFs in {args.pdf_dir} ...")
    index, metadata, bm25, pdf_names = build_indexes(Path(args.pdf_dir), embed_model)
    print(f"  {len(pdf_names)} PDF(s), {len(metadata)} chunks")

    # ---- Eval set ----
    if args.generate:
        from src.llm import generate_answer_gemini
        from src.testset_generator import generate_eval_set
        print(f"Generating {args.generate} + {args.unanswerable} synthetic questions...")
        items = generate_eval_set(metadata, generate_answer_gemini,
                                  n_questions=args.generate,
                                  n_unanswerable=args.unanswerable,
                                  progress_cb=progress("generating"))
        save_eval_set(items, args.save_eval_set)
        print(f"  saved {len(items)} items -> {args.save_eval_set}")
        if args.generate_only:
            print("Review the file, delete weak questions, then rerun with --eval-set.")
            return
        eval_set = validate_eval_set(items)
    else:
        eval_set = load_eval_set(args.eval_set)

    if args.limit:
        eval_set = eval_set[: args.limit]

    # ---- Models ----
    reranker = None
    if any(DEFAULT_CONFIGS[c].use_reranker for c in configs):
        from src.reranker import load_reranker
        print("Loading reranker...")
        reranker = load_reranker()

    llm_pipeline = None
    if not args.retrieval_only and args.generator == "local":
        from src.llm import load_llm
        print("Loading local LLM...")
        llm_pipeline = load_llm()

    judge_fn = None
    if not args.retrieval_only and not args.no_judge:
        judge_fn = make_gemini_judge(sleep_seconds=args.judge_sleep)

    from src.pipeline import run_rag_pipeline, run_retrieval_only

    # ---- Run ----
    all_rows = []
    for name in configs:
        cfg = DEFAULT_CONFIGS[name]
        bm25_index = bm25 if cfg.use_bm25 else None
        rr = reranker if cfg.use_reranker else None

        if args.retrieval_only:
            def run_fn(q, b=bm25_index, r=rr):
                return run_retrieval_only(q, embed_model, index, metadata,
                                          k=args.k, bm25_index=b, reranker=r)
        else:
            def run_fn(q, b=bm25_index, r=rr):
                return run_rag_pipeline(q, embed_model, index, metadata, llm_pipeline,
                                        generator=args.generator, k=args.k,
                                        bm25_index=b, reranker=r)

        print(f"Evaluating config '{name}' on {len(eval_set)} questions...")
        all_rows += run_evaluation(eval_set, run_fn, name, args.k,
                                   embed_model=embed_model, judge_fn=judge_fn,
                                   progress_cb=progress(name))

    # ---- Save ----
    import pandas as pd

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) / stamp
    suffix = 1
    while out_dir.exists():
        out_dir = Path(args.out) / f"{stamp}_{suffix}"
        suffix += 1
    out_dir.mkdir(parents=True)

    summary = summarize(all_rows)
    run_info = {
        "Timestamp": stamp,
        "PDFs": len(pdf_names),
        "Chunks": len(metadata),
        "Questions": len(eval_set),
        "Top-k": args.k,
        "Embedding model": EMBEDDING_MODEL_NAME,
        "Chunking": f"{CHUNK_SIZE}/{CHUNK_OVERLAP}",
        "Generator": "none (retrieval only)" if args.retrieval_only
                     else (args.generator if args.generator == "gemini" else LLM_MODEL_NAME),
        "LLM judge": "Gemini" if judge_fn else "off",
    }

    pd.DataFrame(all_rows).to_csv(out_dir / "per_question.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    with open(out_dir / "summary.json", "w") as f:
        json.dump({"run_info": run_info, "summary": summary.to_dict(orient="records")},
                  f, indent=2, default=str)
    (out_dir / "report.md").write_text(to_markdown_report(summary, run_info))

    history_path = Path(args.out) / "history.csv"
    hist = summary.copy()
    hist.insert(0, "timestamp", stamp)
    hist["generator"] = run_info["Generator"]
    hist["k"] = args.k
    hist.to_csv(history_path, mode="a", header=not history_path.exists(), index=False)

    print()
    print(to_markdown_report(summary, run_info).split("## Metric guide")[0])
    print(f"Results saved to {out_dir}")


if __name__ == "__main__":
    main()
