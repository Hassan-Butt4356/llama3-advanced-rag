# 🦙 llama3-advanced-rag

A production-grade RAG system built with **LlamaIndex + Ollama (llama3 + nomic-embed-text) + ChromaDB**.

Supports PDF, CSV, and XLSX ingestion, sentence-window retrieval, general-question fallback, per-query hallucination detection, and a full batch evaluation suite.

---

## ✨ Features

| Feature | Details |
|---------|---------|
| **Multi-format ingestion** | PDF, CSV, XLSX via LlamaIndex file readers |
| **Sentence-window retrieval** | Stores surrounding sentence context → richer answers |
| **Smart routing** | Low-score retrieval → falls back to direct LLM (no context injection) |
| **Hallucination detection** | FaithfulnessEvaluator + RelevancyEvaluator per query |
| **Batch evaluation** | Faithfulness / Relevancy / Correctness (with optional reference answers) |
| **Persistent index** | ChromaDB — fast reload, no re-embedding on restart |
| **Self-contained notebook** | `notebook/rag_full_test.ipynb` — zero folder dependencies |

---

## 📁 Project Structure

```
llama3-advanced-rag/
│
├── config.py                      # All paths, model names, thresholds
│
├── scripts/
│   ├── __init__.py
│   ├── load_and_chunk.py          # Step 1 – ingest PDF/CSV/XLSX, parse nodes
│   ├── build_index.py             # Step 2 – embed + persist to ChromaDB
│   ├── query.py                   # Step 3 – RAG + general fallback + chat loop
│   ├── evaluate.py                # Step 4 – batch eval suite
│   └── detect_hallucination.py   # Step 5 – per-query hallucination scoring
│
├── my_data/                       # ← Drop your PDF/CSV/XLSX files here
├── rag_storage/                   # Auto-created: ChromaDB persisted index
├── eval_results/                  # Auto-created: JSON evaluation reports
│
├── notebook/
│   └── rag_full_test.ipynb        # Self-contained notebook
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### 1. Prerequisites

Make sure Ollama is installed and running, then pull the required models:

```bash
ollama pull llama3
ollama pull nomic-embed-text
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your documents

Drop any `.pdf`, `.csv`, or `.xlsx` files into `my_data/`.

### 4. Build the index

```bash
python -m scripts.build_index
```

Add `--rebuild` to wipe and re-index from scratch:

```bash
python -m scripts.build_index --rebuild
```

### 5. Start the interactive chat loop

```bash
python -m scripts.query
```

- Type your question → get RAG or general answer automatically
- Prepend `noeval ` to skip the hallucination check on a query

### 6. Run batch evaluation

```bash
python -m scripts.evaluate
```

Pass your own question file:

```bash
python -m scripts.evaluate --questions my_questions.json
```

`my_questions.json` format:
```json
[
  {"query": "What are the key findings?"},
  {"query": "What year was this published?", "reference": "2023"}
]
```

Reports are saved to `eval_results/report_<timestamp>.json`.

---

## 📓 Notebook

`notebook/rag_full_test.ipynb` is completely self-contained — no project file structure needed.

1. Open in Jupyter
2. Drop files into `my_data/` (the notebook creates this folder)
3. Run cells top to bottom

---

## ⚙️ Configuration

All settings are in `config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `LLM_MODEL` | `llama3` | Ollama model for generation + evaluation |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `CHUNK_SIZE` | `512` | Token chunk size |
| `WINDOW_SIZE` | `3` | Sentence window either side of match |
| `SIMILARITY_TOP_K` | `5` | Retrieved chunks per query |
| `FALLBACK_SCORE_THRESHOLD` | `0.30` | Below this → skip RAG, use general LLM |
| `FAITHFULNESS_THRESHOLD` | `0.50` | Below this → HIGH hallucination warning |
| `RELEVANCY_THRESHOLD` | `0.50` | Below this → MEDIUM warning |

---

## 🧠 Architecture

```
                    ┌──────────────────────────────────────────┐
                    │              User Query                  │
                    └────────────────────┬─────────────────────┘
                                         │
                            ┌────────────▼────────────┐
                            │  Retrieve top-K nodes   │
                            │  (ChromaDB cosine sim)  │
                            └────────────┬────────────┘
                                         │
                         ┌───────────────▼──────────────────┐
                         │   Best score < 0.30?             │
                         └───────┬───────────────┬──────────┘
                                 │ YES            │ NO
                    ┌────────────▼───┐   ┌────────▼──────────────┐
                    │  Direct LLM   │   │  RAG Answer            │
                    │  (no context) │   │  + Hallucination Check │
                    └───────────────┘   └────────────────────────┘
                                                  │
                                    ┌─────────────▼────────────┐
                                    │  FaithfulnessEvaluator   │
                                    │  RelevancyEvaluator      │
                                    │  → LOW / MEDIUM / HIGH   │
                                    └──────────────────────────┘
```

---

## 🗂️ Supported File Formats

| Format | Reader | Notes |
|--------|--------|-------|
| `.pdf` | `PDFReader` | Text PDFs; scanned PDFs need OCR pre-processing |
| `.csv` | `PandasCSVReader` | Each row → 1 LlamaIndex document |
| `.xlsx` / `.xls` | `PandasExcelReader` | Each row → 1 document; multi-sheet supported |

---

## 📊 Evaluation Scores Explained

| Metric | What it measures | Range |
|--------|-----------------|-------|
| **Faithfulness** | Is the answer grounded in retrieved context? | 0–1 (higher = better) |
| **Relevancy** | Are retrieved chunks relevant to the question? | 0–1 (higher = better) |
| **Correctness** | Is the answer factually correct vs. reference? | 0–1 (requires reference) |

Hallucination risk:
- ✅ **LOW** — both faithfulness ≥ 0.5 and relevancy ≥ 0.5
- ⚠️ **MEDIUM** — faithfulness OK but retrieval weak
- 🚨 **HIGH** — faithfulness < 0.5 (answer not grounded in documents)

---

## ⚠️ Known Limitation — Faithfulness Score with SentenceWindowNodeParser

This project uses `SentenceWindowNodeParser` + `MetadataReplacementPostProcessor` for richer retrieval. Here is how it works:

- Each node stored in ChromaDB contains a **single sentence** (the raw chunk text).
- At query time, `MetadataReplacementPostProcessor` **replaces** that sentence with its surrounding window (±3 sentences) before passing context to the LLM.
- The LLM therefore sees and answers from the **expanded window**.

**The problem**: `FaithfulnessEvaluator` uses `llama3` as a judge and compares the generated answer against the **original raw node text** (the single sentence), not the expanded window. Since the answer was generated from the fuller window context but the evaluator only sees the short snippet, it cannot verify the answer and returns `faithfulness_score: 0.0`.

**What this means in practice**:

| Score | Interpretation |
|-------|---------------|
| `relevancy_score: 1.0` ✅ | Retrieved chunks are relevant — retrieval is working correctly |
| `faithfulness_score: 0.0` 🚨 | **Does NOT mean hallucination** — it means the evaluator can't see the full window the LLM used |

> **Rule of thumb**: When using `SentenceWindowNodeParser`, treat `relevancy_score` as the primary trust signal. A high relevancy score with a coherent answer means your RAG is working correctly, even if faithfulness reports `0.0`.

This is a known LlamaIndex limitation when combining sentence-window retrieval with LLM-based evaluators.

---