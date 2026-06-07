import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from llama_index.core import Settings
from llama_index.llms.ollama import Ollama

from config import (
    OLLAMA_BASE_URL, LLM_MODEL,
    SIMILARITY_TOP_K, RESPONSE_MODE, FALLBACK_SCORE_THRESHOLD,
)
from scripts.build_index import build_index, get_query_engine, configure_settings
from scripts.detect_hallucination import evaluate_response   # per-query scoring


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _best_score(response) -> float:
    """Extract the highest similarity score from a query response."""
    scores = []
    for node in response.source_nodes:
        s = node.score if node.score is not None else 0.0
        scores.append(s)
    return max(scores) if scores else 0.0


def _direct_llm_answer(question: str) -> str:
    """Answer a general (non-document) question directly via Ollama."""
    llm: Ollama = Settings.llm
    resp = llm.complete(question)
    return resp.text


# ─── Main Query Function ───────────────────────────────────────────────────────

def smart_query(query_engine, question: str, run_hallucination_check: bool = True):
    """
    Route the question:
      1. Retrieve context via RAG.
      2. If best similarity score < threshold → fallback to direct LLM.
      3. Otherwise → return RAG answer + optional hallucination scores.

    Returns a dict:
      {
        "question":     str,
        "answer":       str,
        "mode":         "rag" | "general",
        "source_nodes": list,   # empty for general mode
        "scores":       dict,   # faithfulness / relevancy (rag mode only)
      }
    """
    # Step 1: attempt RAG retrieval
    rag_response = query_engine.query(question)
    best = _best_score(rag_response)

    if best < FALLBACK_SCORE_THRESHOLD:
        # ── General fallback ──────────────────────────────────────────────
        print(f"\n[router] Best similarity={best:.3f} < {FALLBACK_SCORE_THRESHOLD} "
              f"→ general LLM answer (no document context)")
        answer = _direct_llm_answer(question)
        return {
            "question":     question,
            "answer":       answer,
            "mode":         "general",
            "source_nodes": [],
            "scores":       {},
        }
    else:
        # ── RAG answer ───────────────────────────────────────────────────
        print(f"\n[router] Best similarity={best:.3f} → RAG mode "
              f"({len(rag_response.source_nodes)} nodes)")
        answer = rag_response.response

        scores = {}
        if run_hallucination_check:
            scores = evaluate_response(question, rag_response)

        return {
            "question":     question,
            "answer":       answer,
            "mode":         "rag",
            "source_nodes": rag_response.source_nodes,
            "scores":       scores,
        }


def _print_result(result: dict):
    """Pretty-print a smart_query result to the terminal."""
    mode_tag = "📄 RAG" if result["mode"] == "rag" else "🌐 General"
    print(f"\n{'─'*60}")
    print(f"{mode_tag}  |  Q: {result['question']}")
    print(f"{'─'*60}")
    print(result["answer"])

    if result["source_nodes"]:
        print(f"\n  Sources ({len(result['source_nodes'])}):")
        for n in result["source_nodes"][:3]:
            fname = n.metadata.get("file_name", "unknown")
            score = f"{n.score:.3f}" if n.score else "n/a"
            snippet = n.get_content()[:80].replace("\n", " ")
            print(f"    [{score}] {fname}: {snippet}…")

    if result["scores"]:
        print(f"\n  Evaluation Scores:")
        for k, v in result["scores"].items():
            print(f"    {k}: {v}")

    print()


# ─── Interactive Chat Loop ─────────────────────────────────────────────────────

def chat_loop():
    print("Loading index …")
    index = build_index()
    qe    = get_query_engine(index, top_k=SIMILARITY_TOP_K, response_mode=RESPONSE_MODE)

    print("\n" + "="*60)
    print("  llama3 Advanced RAG — Interactive Query")
    print("  Type 'exit' or 'quit' to stop.")
    print("  Type 'noeval' before your question to skip hallucination check.")
    print("="*60 + "\n")

    while True:
        try:
            raw = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not raw:
            continue
        if raw.lower() in ("exit", "quit"):
            print("Bye!")
            break

        run_eval = True
        question = raw
        if raw.lower().startswith("noeval "):
            run_eval = False
            question = raw[7:].strip()

        result = smart_query(qe, question, run_hallucination_check=run_eval)
        _print_result(result)


if __name__ == "__main__":
    chat_loop()
