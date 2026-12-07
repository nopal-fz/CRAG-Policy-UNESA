# CRAG UNESA Academic Policy QA

**Live demo:** https://crag-policy-unesa.streamlit.app/ (Groq backend, 15 questions per session)

[![retrieval-eval](https://github.com/nopal-fz/CRAG-Policy-UNESA/actions/workflows/eval.yml/badge.svg)](https://github.com/nopal-fz/CRAG-Policy-UNESA/actions/workflows/eval.yml)

## Overview

This project implements a **Corrective Retrieval-Augmented Generation (CRAG)** system for question answering over **UNESA Academic Policy (Pedoman Akademik) PDF documents**. The system is designed to provide **evidence-grounded answers**, reduce hallucinations, and explicitly abstain when sufficient evidence is not found.

Unlike simple RAG demos, this project focuses on **engineering reliability** for long, structured, and policy-heavy documents.

---

## Motivation

Initially, this project was planned as a **PEFT fine-tuning** experiment. However, for academic policy documents:

* Creating a high-quality custom QA dataset is costly and time-consuming
* Fine-tuning does not guarantee factual correctness
* Computational cost is relatively high compared to the benefit

CRAG was chosen instead because it:

* Grounds every answer in retrieved evidence
* Explicitly prevents hallucination
* Is more suitable for official policy documents

---

## Data Source

* **Primary data**: Pedoman Administrasi Akademik dan Kelulusan UNESA 2024 (PDF)
* Language: Indonesian
* Characteristics:

  * Long-form document
  * Hierarchical structure (BAB, Section, Subsection)
  * Policy-oriented content requiring strict grounding

---

## System Architecture

**High-level pipeline:**

1. PDF parsing and structure-aware chunking
2. Metadata-enriched chunk indexing (BAB, Section, page range)
3. Hybrid retrieval (Dense Vector + Lexical/BM25)
4. Cross-encoder reranking
5. CRAG gating (rerank + coverage)
6. Evidence-grounded answer generation
7. Abstention when evidence is insufficient

---

## Key Design Decisions

### 1. Structure-Aware Chunking

Chunks are created based on semantic and document structure boundaries rather than fixed token length to avoid context mixing between sections.

### 2. Hybrid Retrieval

Combines:

* Dense vector similarity (semantic match)
* Lexical matching (keyword overlap)

This improves recall for formal policy language.

### 3. Reranking + Rank Fusion

A cross-encoder reranker scores how well each chunk answers the question. Its ranking is fused with the hybrid ranking using reciprocal rank fusion (RRF) before the top chunk is chosen, because the reranker alone was measurably worse on this document (see Evaluation).

### 4. CRAG Gate

The system only generates an answer if:

* Rerank score exceeds a minimum threshold
* Evidence coverage is sufficient

Otherwise, the system explicitly responds with *"Tidak ditemukan"* to prevent hallucination.

### 5. Section-Level Context Filtering

Only the **top-ranked section** is passed to the LLM to avoid context contamination across unrelated policy sections.

---

## Evaluation

[![retrieval-eval](https://github.com/nopal-fz/CRAG-Policy-UNESA/actions/workflows/eval.yml/badge.svg)](https://github.com/nopal-fz/CRAG-Policy-UNESA/actions/workflows/eval.yml)

Every change to retrieval code runs an automated evaluation in GitHub Actions, and the build fails if top-1 retrieval quality drops below `eval/thresholds.json`.

**Golden set** (`eval/golden_set.jsonl`): 73 questions written from the 2024 policy PDF.

* 58 answerable questions, labeled with the section(s) that contain the answer (labels use BAB + section, not chunk IDs, so they survive re-chunking). 8 are phrased casually, the way students actually ask.
* 15 unanswerable questions that sound plausible but are not covered by the document (UKT amounts, KIP Kuliah, thesis defense procedure, the S-1 Sains Data degree whose row in the degree table is empty, etc.).

### Retrieval

Only the top-ranked chunk is passed to the LLM, so **hit@1** is the metric that matters most. Results on the 58 answerable questions, CPU, no query transformation:

| Configuration | hit@1 | hit@3 | MRR@10 |
|---|---|---|---|
| Dense (multilingual-e5-small) | 0.879 | 0.948 | 0.918 |
| BM25 | 0.914 | 0.983 | 0.949 |
| Hybrid (0.7 dense + 0.3 BM25) | 0.914 | 1.000 | 0.954 |
| Hybrid + rerank (bge-reranker-base), previous default | 0.776 | 0.931 | 0.850 |
| **Hybrid + RRF(hybrid, rerank), current default** | **0.948** | **1.000** | **0.974** |

What the evaluation showed:

* **The cross-encoder alone made retrieval worse.** It pulled questions such as "Berapa IPK minimal untuk lulus?" toward the long degree-table chunks. Fusing the hybrid and rerank rankings with reciprocal rank fusion keeps the reranker's gains and removes most of its mistakes, so `crag_retrieve` now orders evidence by RRF while the CRAG gate still uses cross-encoder scores.
* **Casual questions are the weak spot.** All three remaining top-1 misses are casual phrasings (hit@1 0.625 casual vs 1.000 formal). LLM query rewriting (`src/retrieval/query_transform.py`) targets this case, but in the current gate-off setup the first attempt always passes, so its variants were never used; it is off by default (`QUERY_TRANSFORM=0`) until variants are fused with RRF and measured.

### CRAG gate

Retrieval-level outcome per question with the app's previous thresholds (`min_rerank=0.10`, `min_cov=0.05`): "correct" means the gate passes and the top-1 chunk is from the right section, or the gate blocks an unanswerable question.

| Evidence ordering | Answerable: right chunk | Answerable: blocked | Unanswerable: blocked | Overall |
|---|---|---|---|---|
| Rerank (previous) | 60.3% | 24.1% | 53.3% | 58.9% |
| RRF (current) | 75.9% | 24.1% | 53.3% | 71.2% |

The keyword-coverage gate is coarse. The threshold pair with the best overall score in the sweep (`min_rerank=0.0`, `min_cov=0.45`, overall 79.5%) gets there by answering more, and still lets 73% of unanswerable questions through; the full sweep is written to `eval/results/gate_sweep.csv`. In practice the answer prompt does most of the abstaining (below).

### Answers (LLM-as-judge)

`eval/generation_eval.py` runs the real pipeline end to end with the same extraction prompt and post-processing, swapping Ollama for Groq so it can run in CI: generator `openai/gpt-oss-20b`, judge `openai/gpt-oss-120b`. The judge scores correctness (1–5, against the reference answer) and faithfulness (every claim supported by the context the generator saw). Runs are traced to LangSmith with the scores attached as feedback.

Results on all 73 questions. Free-tier token limits split some runs in two; each question is counted once, from the first run that reached it.

| Configuration | Answerable: answered | Answerable: correct (≥ 4) | Faithful (of answered) | Unanswerable: abstained | Overall |
|---|---|---|---|---|---|
| Rerank ordering + gate 0.10/0.05 (previous) | 58.6% | 55.2% | 85.3% | 15/15 | 64.4% |
| RRF ordering + gate 0.10/0.05 | 72.4% | 69.0% | 90.5% | 14/15 | 74.0% |
| **RRF ordering, no gate (current app default)** | 91.4% | **86.2%** | 84.9% | 13/15 | **86.3%** |

On this corpus the gate blocked far more answerable questions than unanswerable ones, and the answer prompt already says "Tidak ditemukan" for most questions outside the document. The app therefore runs with both thresholds at 0; set `GATE_MIN_RERANK` and `GATE_MIN_COV` for stricter behaviour. The trade-off is one or two extra unanswerable questions answered (the KKN question gets an unrelated answer about non-active status) and slightly lower faithfulness.

Typical unfaithful answers add true but unstated details, for example translating a degree into English when the context only gives the Indonesian name.

### Bugs found by the evaluation

* `scripts/chunk.py` did not reset `page_start` at a new heading, so cited page ranges were wrong (for example "F. Status Aktif" was cited as pages 2–5 instead of 5). Fixed.
* The reranker was hard-coded to `device="cuda"`. It now uses CUDA when available and falls back to CPU.
* The answer parser read the model's JSON with a non-greedy regex, so a quoted grade such as `nilai \"E\"` was cut to `nilai \`. Two answers about sanctions lost the grade this way and scored 3/5. The parser now uses `json.loads`, with an escape-aware regex as fallback; the table above was measured before this fix, and re-running those two questions afterwards scores both 5/5.
* The predikat yudisium table exists in the PDF but is not extracted as text, so questions about cumlaude IPK ranges cannot be answered. It is kept in the golden set as an unanswerable case.

### Running it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r eval/requirements-eval.txt
python -m eval.retrieval_eval --check          # retrieval + gate, CPU only

pip install -r eval/requirements-generation.txt
export GROQ_API_KEY=...                        # optional: LANGSMITH_API_KEY
python -m eval.generation_eval                 # end-to-end answers
```

In CI, `retrieval-eval` runs on every push or PR that touches retrieval code, and `generation-eval` is started manually from the Actions tab.

### Limitations

* One document and 73 questions written by one person; the numbers are indicative, not a benchmark.
* The judge is itself an LLM and can be wrong; failing cases are printed in the CI log so they can be checked by hand.
* Query transformation is excluded from all runs above.

---

## LLM & Tools

* **LLM**: Ollama (Qwen2.5 7B Instruct)
* **Frameworks**: LangChain, Streamlit
* **Vector Database**: Qdrant
* **Retrieval**: Hybrid (Dense + Lexical)
* **Frontend**: Streamlit

---

## Running the App

The app indexes the 30 chunks into an in-memory Qdrant at startup, so no database is needed.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r deploy/requirements-app.txt

# Local LLM via Ollama (default)
ollama pull qwen2.5:7b-instruct
streamlit run app/streamlit_app.py

# Or Groq
LLM_PROVIDER=groq GROQ_API_KEY=... streamlit run app/streamlit_app.py
```

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `groq` |
| `LLM_MODEL` | `qwen2.5:7b-instruct` / `openai/gpt-oss-20b` | Chat model for query transform and answers |
| `OLLAMA_BASE_URL` | Ollama default | e.g. `http://host.docker.internal:11434` from Docker |
| `QDRANT_URL` | unset (in-memory) | Use an external Qdrant indexed with `src/indexing/index_qdrant.py` |
| `MAX_QUESTIONS_PER_SESSION` | `0` (unlimited) | Protects a shared API quota on public demos |
| `GATE_MIN_RERANK`, `GATE_MIN_COV` | `0`, `0` | CRAG gate thresholds; raise for stricter abstention (see Evaluation) |
| `QUERY_TRANSFORM` | `0` | `1` = LLM query rewriting (3 extra calls per question) |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | unset | Trace every question to LangSmith and show a thumbs feedback widget |

With Docker: `docker build -t crag-unesa .` then `docker run -p 8501:7860 -e LLM_PROVIDER=groq -e GROQ_API_KEY=... crag-unesa`.

### Deployment

The [public demo](https://crag-policy-unesa.streamlit.app/) runs on Streamlit Community Cloud straight from this repository (`app/streamlit_app.py`, dependencies from `requirements.txt` with CPU-only torch). It uses Groq, configured through the app's secrets:

```toml
LLM_PROVIDER = "groq"
GROQ_API_KEY = "..."
MAX_QUESTIONS_PER_SESSION = "15"
```

### Observability

With the LangSmith variables set, each question becomes one trace named `crag_question`: `crag_retrieve` (with `dense_search`, `bm25_search` and `rerank` under it) and the LLM call nest beneath it, so latency per stage, the chunk the LLM read and the raw model output are visible per question. Retrieval steps log chunk ids, sections and scores rather than full text (`src/tracing.py`). The thumbs widget under each answer is stored on that trace as `user_thumbs` feedback (1 = helpful, 0 = not). Without the variables every decorator is a no-op.

`.github/workflows/container-check.yml` builds the Docker image on every push that touches the app and loads the page plus the retrieval stack inside it with `deploy/smoke_test.py`, which also reports memory use (about 1.5 GB with both models loaded). The app itself shows the page immediately and loads the models on the first question.

---

## Example Behavior

**Question:**

> Jelaskan mekanisme undur diri di UNESA secara lengkap

**System Behavior:**

* Retrieves section *BAB I – I. Status Undur Diri*
* Filters unrelated sections (e.g., Registrasi, Yudisium)
* Generates a concise, evidence-based answer
* Includes explicit section and page reference

---

## Project Structure

```
crag-unesa-policy-qa/
├── data/
│   ├── policy.pdf
├── scripts/
│   ├── chunk.py
│   ├── ingest_pdf.py
│   ├── inspect_chunk.py
├── src/
│   ├── retrieval/
│   ├── generation/
│   ├── utils/
│   └── prompts/
│   └── indexing/
├── deploy/
│   ├── prepare.py           # build-time chunking + model download
│   └── smoke_test.py
├── eval/
│   ├── golden_set.jsonl
│   ├── retrieval_eval.py
│   └── generation_eval.py
├── app/
│   └── streamlit_app.py
├── README.md
└── .gitignore
└── docker-compose.yaml
└── requirements.txt
```

---

## Key Takeaways

* Reliable RAG systems are more about **engineering decisions** than model size
* Chunking and metadata design are critical for policy documents
* Preventing hallucination is more important than maximizing answer rate

---

## Disclaimer

This project is built for **educational and portfolio purposes**. The system does not replace official academic information sources.

---

## Author

Naufal Faiz
