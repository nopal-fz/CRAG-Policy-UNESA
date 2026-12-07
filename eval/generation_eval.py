"""End-to-end answer evaluation with Groq as generator and LLM judge.

Every golden question goes through the real CRAG path (hybrid retrieval, rerank, gate,
OllamaAnswerer prompt and post-processing); only the chat model is swapped for Groq so it
can run in CI. A second, larger Groq model judges each answer against the reference and
the context the generator actually saw.

Env:
    GROQ_API_KEY       required
    GEN_MODEL          generator model, default openai/gpt-oss-20b
    JUDGE_MODEL        judge model, default openai/gpt-oss-120b
    LANGSMITH_API_KEY  optional; when set, runs are traced and scores logged as feedback
    SLEEP_SEC          pause between questions to respect free-tier rate limits (default 2)

Usage:
    python -m eval.generation_eval [--limit 10] [--min-rerank 0.10 --min-cov 0.05]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if os.getenv("LANGSMITH_API_KEY"):
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_PROJECT", "crag-unesa-eval")

from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from groq import RateLimitError  # noqa: E402
from langchain_groq import ChatGroq  # noqa: E402
from langsmith import Client, traceable  # noqa: E402
from langsmith.run_helpers import get_current_run_tree  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from eval.retrieval_eval import CURRENT_GATE, EMBED_MODEL, GOLDEN, OUT, RERANK_MODEL, build_chunks  # noqa: E402
from src.generation.ollama_generate import OllamaAnswerer, _build_context, _pick_top_payload  # noqa: E402
from src.indexing.index_qdrant import index_chunks  # noqa: E402
from src.quantize import maybe_quantize_embedder  # noqa: E402
from src.retrieval.crag import crag_retrieve  # noqa: E402
from src.retrieval.hybrid_retriever import build_bm25  # noqa: E402
from src.retrieval.reranker import Reranker  # noqa: E402

GEN_MODEL = os.getenv("GEN_MODEL", "openai/gpt-oss-20b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")
ABSTAIN_MARKER = "tidak ditemukan"

JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Kamu penilai jawaban sistem tanya-jawab pedoman akademik. Nilai secara ketat dan jujur. "
     "Balas HANYA dengan JSON valid tanpa teks lain."),
    ("human",
     "PERTANYAAN:\n{question}\n\n"
     "JAWABAN ACUAN (benar):\n{reference}\n\n"
     "KONTEKS yang dilihat sistem:\n{context}\n\n"
     "JAWABAN SISTEM:\n{answer}\n\n"
     "Nilai dua hal:\n"
     "1. correctness (1-5): seberapa tepat JAWABAN SISTEM menjawab PERTANYAAN dibanding JAWABAN ACUAN. "
     "5 = lengkap dan benar, 4 = benar dengan detail kecil hilang, 3 = sebagian benar, "
     "2 = sebagian besar salah atau tidak menjawab, 1 = salah total.\n"
     "2. faithful (true/false): apakah SEMUA klaim di JAWABAN SISTEM didukung KONTEKS. "
     "Klaim yang benar tapi tidak ada di konteks tetap dihitung tidak didukung.\n\n"
     'Format: {{"correctness": <1-5>, "faithful": <true|false>, '
     '"unsupported_claims": ["..."], "reason": "<satu kalimat>"}}'),
])


def parse_json(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"judge returned no JSON: {text[:200]}")
    return json.loads(m.group(0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (0 = all)")
    ap.add_argument("--start", type=int, default=0, help="skip the first N questions (resume after a rate limit)")
    ap.add_argument("--min-rerank", type=float, default=CURRENT_GATE["min_rerank"])
    ap.add_argument("--min-cov", type=float, default=CURRENT_GATE["min_cov"])
    args = ap.parse_args()

    if not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY is not set")
        return 2

    golden = [json.loads(line) for line in open(GOLDEN, encoding="utf-8")]
    golden = golden[args.start:]
    if args.limit:
        golden = golden[: args.limit]

    chunks = build_chunks()
    payloads = [{k: c.get(k) for k in ("chunk_id", "bab", "section", "subsection", "page_start", "page_end", "text")}
                for c in chunks]
    embedder = maybe_quantize_embedder(SentenceTransformer(EMBED_MODEL))
    client = QdrantClient(":memory:")
    index_chunks(client, embedder, chunks)
    bm25 = build_bm25(payloads)
    reranker = Reranker(RERANK_MODEL, device=None)

    answerer = OllamaAnswerer(llm=ChatGroq(model=GEN_MODEL, temperature=0.0, max_retries=6))
    judge = JUDGE_PROMPT | ChatGroq(model=JUDGE_MODEL, temperature=0.0, max_retries=6)
    ls_client = Client() if os.getenv("LANGSMITH_API_KEY") else None
    sleep_sec = float(os.getenv("SLEEP_SEC", "2"))

    @traceable(name="crag_answer", run_type="chain")
    def answer_question(question: str) -> Dict[str, Any]:
        top, debug = crag_retrieve(
            question, client, embedder, payloads, bm25, reranker, qt=None,
            min_rerank=args.min_rerank, min_cov=args.min_cov,
        )
        answer = answerer.answer(question, top)
        context = _build_context(_pick_top_payload(top)) if top else ""
        run = get_current_run_tree()
        return {"answer": answer, "context": context, "gate_passed": bool(top),
                "run_id": str(run.id) if run else None,
                "trace_id": str(run.trace_id) if run else None,
                "session_id": str(run.session_id) if run and getattr(run, "session_id", None) else None}

    def run_one(i: int, g: Dict[str, Any]) -> Dict[str, Any]:
        out = answer_question(g["question"])
        abstained = ABSTAIN_MARKER in out["answer"].lower()
        row = {"id": g["id"], "answerable": g["answerable"], "style": g["style"], "question": g["question"],
               "abstained": abstained, "gate_passed": out["gate_passed"], "answer": out["answer"],
               "correctness": None, "faithful": None, "unsupported_claims": "", "reason": ""}

        if g["answerable"] and not abstained:
            verdict = parse_json(judge.invoke({
                "question": g["question"], "reference": g["reference_answer"],
                "context": out["context"], "answer": out["answer"],
            }).content)
            row.update(correctness=int(verdict["correctness"]), faithful=bool(verdict["faithful"]),
                       unsupported_claims=" | ".join(verdict.get("unsupported_claims") or []),
                       reason=verdict.get("reason", ""))

        if ls_client and out["run_id"]:
            fb = {"abstained": abstained}
            if row["correctness"] is not None:
                fb.update(correctness=row["correctness"] / 5, faithful=row["faithful"])
            if not g["answerable"]:
                fb["correct_abstain"] = abstained
            for key, score in fb.items():
                try:
                    ls_client.create_feedback(out["run_id"], key=key, score=float(score),
                                              trace_id=out["trace_id"], session_id=out["session_id"])
                except Exception as e:  # tracing must never break the eval
                    print(f"  langsmith feedback failed: {e}")

        print(f"[{args.start + i}/{args.start + len(golden)}] {g['id']} gate={out['gate_passed']} "
              f"abstained={abstained} correctness={row['correctness']} faithful={row['faithful']}")
        if (g["answerable"] and (abstained or (row["correctness"] or 5) < 4 or row["faithful"] is False)) \
                or (not g["answerable"] and not abstained):
            # artifacts may be unreachable, so leave enough in the log to debug failures
            print(f"    Q: {g['question']}")
            print(f"    A: {out['answer'][:300]!r}")
            if row["reason"]:
                print(f"    judge: {row['reason']} | unsupported: {row['unsupported_claims'][:200]}")
        return row

    rows: List[Dict[str, Any]] = []
    stopped_early = False
    for i, g in enumerate(golden, 1):
        try:
            rows.append(run_one(i, g))
        except RateLimitError as e:
            # keep what we have; rerun later with --start to finish
            print(f"Rate limit hit at {g['id']}: {e}")
            print(f"Resume with: --start {args.start + i - 1}")
            stopped_early = True
            break
        time.sleep(sleep_sec)

    if rows:
        write_results(rows, args, stopped_early)
    return 3 if stopped_early else 0


def write_results(rows: List[Dict[str, Any]], args: argparse.Namespace, stopped_early: bool) -> None:
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if not r["abstained"]]
    metrics = {
        "gen_model": GEN_MODEL, "judge_model": JUDGE_MODEL,
        "gate": {"min_rerank": args.min_rerank, "min_cov": args.min_cov},
        "start": args.start, "stopped_early": stopped_early,
        "n_answerable": len(ans), "n_unanswerable": len(una),
        "answerable_answer_rate": len(answered) / len(ans) if ans else None,
        "answerable_correct_rate": sum((r["correctness"] or 0) >= 4 for r in ans) / len(ans) if ans else None,
        "mean_correctness_when_answered": (sum(r["correctness"] for r in answered) / len(answered)) if answered else None,
        "faithfulness_when_answered": (sum(r["faithful"] for r in answered) / len(answered)) if answered else None,
        "unanswerable_abstain_rate": sum(r["abstained"] for r in una) / len(una) if una else None,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "generation_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    with open(OUT / "generation_per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
