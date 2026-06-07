import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from llama_index.core.evaluation import (
    FaithfulnessEvaluator,
    RelevancyEvaluator,
    CorrectnessEvaluator,
)
from llama_index.core import Settings

from config import EVAL_DIR, SIMILARITY_TOP_K, RESPONSE_MODE
from scripts.build_index import build_index, get_query_engine, configure_settings


# ─── Default test questions (edit to match your documents) ────────────────────
EVAL_QUESTIONS = [
    {"query": "Summarize the main topics covered in the documents."},
    {"query": "What are the key findings or conclusions?"},
    {"query": "List any numerical data, statistics or metrics mentioned."},
    {"query": "Who are the main entities (people, organisations, products) referenced?"},
    {"query": "What recommendations or next steps are suggested?"},
]


# ─── Evaluators ───────────────────────────────────────────────────────────────

def run_evaluation(questions: list[dict]) -> dict:
    """
    Parameters
    ----------
    questions : list of dicts with keys 'query' (required) and 'reference' (optional).

    Returns
    -------
    report dict that gets saved as JSON.
    """
    faith_eval   = FaithfulnessEvaluator(llm=Settings.llm)
    relev_eval   = RelevancyEvaluator(llm=Settings.llm)
    correct_eval = CorrectnessEvaluator(llm=Settings.llm)

    index = build_index()
    qe    = get_query_engine(index, top_k=SIMILARITY_TOP_K, response_mode=RESPONSE_MODE)

    results  = []
    f_scores = []
    r_scores = []
    c_scores = []

    print(f"\nRunning evaluation on {len(questions)} question(s) …\n")

    for i, item in enumerate(questions, 1):
        query     = item["query"]
        reference = item.get("reference", None)

        print(f"[{i}/{len(questions)}] {query}")

        # ── RAG query ─────────────────────────────────────────────────────────
        try:
            response = qe.query(query)
            answer   = response.response
        except Exception as e:
            print(f"  ❌ Query failed: {e}")
            results.append({"query": query, "error": str(e)})
            continue

        row = {"query": query, "answer": answer}

        # ── Faithfulness ──────────────────────────────────────────────────────
        try:
            fr = faith_eval.evaluate_response(query=query, response=response)
            row["faithfulness_score"]   = round(float(fr.score or 0), 3)
            row["faithfulness_pass"]    = fr.passing
            row["faithfulness_feedback"]= fr.feedback or ""
            f_scores.append(row["faithfulness_score"])
        except Exception as e:
            row["faithfulness_error"] = str(e)

        # ── Relevancy ─────────────────────────────────────────────────────────
        try:
            rr = relev_eval.evaluate_response(query=query, response=response)
            row["relevancy_score"]   = round(float(rr.score or 0), 3)
            row["relevancy_pass"]    = rr.passing
            row["relevancy_feedback"]= rr.feedback or ""
            r_scores.append(row["relevancy_score"])
        except Exception as e:
            row["relevancy_error"] = str(e)

        # ── Correctness (only if reference provided) ──────────────────────────
        if reference:
            try:
                cr = correct_eval.evaluate(
                    query=query, response=answer, reference=reference
                )
                row["correctness_score"]    = round(float(cr.score or 0), 3)
                row["correctness_pass"]     = cr.passing
                row["correctness_feedback"] = cr.feedback or ""
                c_scores.append(row["correctness_score"])
            except Exception as e:
                row["correctness_error"] = str(e)

        # ── Source metadata ───────────────────────────────────────────────────
        row["sources"] = [
            {
                "file": n.metadata.get("file_name", "?"),
                "score": round(n.score, 3) if n.score else None,
            }
            for n in response.source_nodes[:3]
        ]

        results.append(row)

        # Quick per-row print
        f = row.get("faithfulness_score", "n/a")
        r = row.get("relevancy_score",    "n/a")
        c = row.get("correctness_score",  "n/a")
        print(f"  Faithfulness={f}  Relevancy={r}  Correctness={c}")

    # ── Summary ───────────────────────────────────────────────────────────────
    summary = {
        "total_questions":       len(questions),
        "avg_faithfulness":      round(sum(f_scores) / len(f_scores), 3) if f_scores else None,
        "avg_relevancy":         round(sum(r_scores) / len(r_scores), 3) if r_scores else None,
        "avg_correctness":       round(sum(c_scores) / len(c_scores), 3) if c_scores else None,
    }

    report = {
        "timestamp": datetime.now().isoformat(),
        "summary":   summary,
        "results":   results,
    }

    # ── Save ──────────────────────────────────────────────────────────────────
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = EVAL_DIR / f"report_{ts}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    # ── Print summary table ───────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  EVALUATION SUMMARY")
    print("="*60)
    print(f"  Questions evaluated : {summary['total_questions']}")
    print(f"  Avg Faithfulness    : {summary['avg_faithfulness']}")
    print(f"  Avg Relevancy       : {summary['avg_relevancy']}")
    print(f"  Avg Correctness     : {summary['avg_correctness']}")
    print(f"\n  Full report saved → {out_path}")
    print("="*60)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--questions", type=str, default=None,
        help="Path to JSON file with evaluation questions"
    )
    args = parser.parse_args()

    configure_settings()

    if args.questions:
        with open(args.questions) as f:
            questions = json.load(f)
    else:
        questions = EVAL_QUESTIONS

    run_evaluation(questions)
