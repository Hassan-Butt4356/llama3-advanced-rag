import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator
from llama_index.core import Settings

from config import FAITHFULNESS_THRESHOLD, RELEVANCY_THRESHOLD


# ─── Evaluator Singletons (created once per session) ──────────────────────────
_faithfulness_eval = None
_relevancy_eval    = None


def _get_evaluators():
    global _faithfulness_eval, _relevancy_eval
    if _faithfulness_eval is None:
        _faithfulness_eval = FaithfulnessEvaluator(llm=Settings.llm)
        _relevancy_eval    = RelevancyEvaluator(llm=Settings.llm)
    return _faithfulness_eval, _relevancy_eval


# ─── Core Evaluation Function ─────────────────────────────────────────────────

def evaluate_response(query: str, response) -> dict:
    """
    Run faithfulness + relevancy evaluation on a RAG response.

    Parameters
    ----------
    query    : The original question string.
    response : LlamaIndex Response object (has .response and .source_nodes).

    Returns
    -------
    dict with keys:
      faithfulness_score   float  0–1
      faithfulness_pass    bool
      faithfulness_feedback str
      relevancy_score      float  0–1
      relevancy_pass       bool
      relevancy_feedback   str
      hallucination_risk   str   "LOW" | "MEDIUM" | "HIGH"
    """
    faith_eval, relev_eval = _get_evaluators()

    # ── Faithfulness ──────────────────────────────────────────────────────────
    try:
        faith_result = faith_eval.evaluate_response(query=query, response=response)
        f_score    = float(faith_result.score) if faith_result.score is not None else 0.0
        f_pass     = faith_result.passing
        f_feedback = faith_result.feedback or ""
    except Exception as e:
        print(f"[hallucination] FaithfulnessEvaluator error: {e}")
        f_score, f_pass, f_feedback = 0.0, False, str(e)

    # ── Relevancy ─────────────────────────────────────────────────────────────
    try:
        relev_result = relev_eval.evaluate_response(query=query, response=response)
        r_score    = float(relev_result.score) if relev_result.score is not None else 0.0
        r_pass     = relev_result.passing
        r_feedback = relev_result.feedback or ""
    except Exception as e:
        print(f"[hallucination] RelevancyEvaluator error: {e}")
        r_score, r_pass, r_feedback = 0.0, False, str(e)

    # ── Risk Level ────────────────────────────────────────────────────────────
    if f_score >= FAITHFULNESS_THRESHOLD and r_score >= RELEVANCY_THRESHOLD:
        risk = "LOW"
    elif f_score < FAITHFULNESS_THRESHOLD:
        risk = "HIGH"    # answer not grounded in context
    else:
        risk = "MEDIUM"  # faithfulness OK but retrieval weak

    scores = {
        "faithfulness_score":    round(f_score, 3),
        "faithfulness_pass":     f_pass,
        "faithfulness_feedback": f_feedback,
        "relevancy_score":       round(r_score, 3),
        "relevancy_pass":        r_pass,
        "relevancy_feedback":    r_feedback,
        "hallucination_risk":    risk,
    }

    # ── Terminal Warning ──────────────────────────────────────────────────────
    risk_icons = {"LOW": "✅", "MEDIUM": "⚠️ ", "HIGH": "🚨"}
    icon = risk_icons.get(risk, "?")
    print(f"\n  {icon} Hallucination Risk: {risk}")
    print(f"     Faithfulness={f_score:.3f} ({'PASS' if f_pass else 'FAIL'})  "
          f"Relevancy={r_score:.3f} ({'PASS' if r_pass else 'FAIL'})")
    if risk == "HIGH":
        print(f"     ⚠  The answer may NOT be grounded in the retrieved documents.")
        print(f"     Faithfulness feedback: {f_feedback[:120]}")

    return scores


# ─── Standalone Demo ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    from scripts.build_index import build_index, get_query_engine, configure_settings

    configure_settings()
    index = build_index()
    qe    = get_query_engine(index)

    demo_q = "What are the key findings in the documents?"
    print(f"\nDemo query: {demo_q}")
    resp = qe.query(demo_q)
    print(f"Answer: {resp.response}\n")
    scores = evaluate_response(demo_q, resp)
    print("\nFull scores:", scores)
