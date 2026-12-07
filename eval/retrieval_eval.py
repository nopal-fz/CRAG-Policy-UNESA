"""Retrieval and CRAG-gate evaluation against eval/golden_set.jsonl.

Runs fully on CPU without Ollama: the PDF is parsed and chunked with the repo's own
scripts, indexed into an in-memory Qdrant, and every question goes through dense, BM25,
hybrid and hybrid+rerank retrieval. Query transformation is skipped because it needs an LLM.

Usage:
    python -m eval.retrieval_eval            # writes eval/results/
    python -m eval.retrieval_eval --check    # also fails if metrics drop below eval/thresholds.json
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from src.indexing.index_qdrant import index_chunks  # noqa: E402
from src.quantize import maybe_quantize_embedder  # noqa: E402
from src.retrieval.crag import evidence_good  # noqa: E402
from src.retrieval.hybrid_retriever import bm25_search, build_bm25, dense_search, merge_hybrid, rrf_fuse  # noqa: E402
from src.retrieval.reranker import Reranker  # noqa: E402

EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "BAAI/bge-reranker-base"
PDF = ROOT / "data" / "pedoman-akademik-unesa-2024.pdf"
GOLDEN = ROOT / "eval" / "golden_set.jsonl"
OUT = ROOT / "eval" / "results"
THRESHOLDS = ROOT / "eval" / "thresholds.json"

# Gate thresholds used by app/streamlit_app.py today (were 0.10 / 0.05 before the eval)
CURRENT_GATE = {"min_rerank": 0.0, "min_cov": 0.0}
K = 10  # depth for MRR
ABLATION_RERANKERS = ["BAAI/bge-reranker-v2-m3"]
def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_chunks() -> List[Dict[str, Any]]:
    pages = _load_script("ingest_pdf").extract_pages(str(PDF))
    return _load_script("chunk").chunk_pages(pages)


def section_key(payload: Dict[str, Any]) -> str:
    return f"{payload.get('bab', '')} | {payload.get('section', '')}"


def first_hit_rank(hits: List[Dict[str, Any]], gold: List[str]) -> int | None:
    for rank, h in enumerate(hits, 1):
        if section_key(h["payload"]) in gold:
            return rank
    return None


def summarize(ranks: List[int | None]) -> Dict[str, float]:
    n = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@3": sum(r is not None and r <= 3 for r in ranks) / n,
        "mrr@10": sum(1 / r for r in ranks if r is not None and r <= K) / n,
    }


def gate_outcomes(rows: List[Dict[str, Any]], min_rerank: float, min_cov: float) -> Dict[str, float]:
    """End-to-end retrieval outcome when only the top-1 chunk reaches the LLM.

    answerable:   correct if the gate passes and the top-1 chunk is from a gold section
    unanswerable: correct if the gate blocks the question (system abstains)
    """
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    passed = lambda r: r["rerank_top"] >= min_rerank and r["coverage"] >= min_cov  # noqa: E731

    answered_correct = sum(passed(r) and r["rank_rerank"] == 1 for r in ans)
    answered_wrong = sum(passed(r) and r["rank_rerank"] != 1 for r in ans)
    false_abstain = sum(not passed(r) for r in ans)
    correct_abstain = sum(not passed(r) for r in una)
    hallucination_risk = sum(passed(r) for r in una)
    return {
        "min_rerank": min_rerank,
        "min_cov": min_cov,
        "answerable_correct": answered_correct / len(ans),
        "answerable_wrong_context": answered_wrong / len(ans),
        "answerable_abstained": false_abstain / len(ans),
        "unanswerable_abstained": correct_abstain / len(una),
        "unanswerable_answered": hallucination_risk / len(una),
        "overall_accuracy": (answered_correct + correct_abstain) / len(rows),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 if metrics fall below thresholds.json")
    ap.add_argument("--ablation", action="store_true",
                    help=f"also evaluate {', '.join(ABLATION_RERANKERS)} and RRF fusion (slow on CPU)")
    args = ap.parse_args()

    t0 = time.time()
    golden = [json.loads(line) for line in open(GOLDEN, encoding="utf-8")]
    chunks = build_chunks()
    payloads = [{k: c.get(k) for k in ("chunk_id", "bab", "section", "subsection", "page_start", "page_end", "text")}
                for c in chunks]

    embedder = maybe_quantize_embedder(SentenceTransformer(EMBED_MODEL))
    client = QdrantClient(":memory:")
    index_chunks(client, embedder, chunks)
    bm25 = build_bm25(payloads)
    rerank_models = [RERANK_MODEL] + (ABLATION_RERANKERS if args.ablation else [])
    rerankers = {m: Reranker(m, device=None, max_length=512) for m in rerank_models}

    rows = []
    for g in golden:
        q = g["question"]
        dense = dense_search(client, embedder, q, topk=20)
        lex = bm25_search(bm25, payloads, q, topk=20)
        hybrid = merge_hybrid([dict(h) for h in dense], [dict(h) for h in lex], topk=30)
        row = {
            "id": g["id"], "answerable": g["answerable"], "style": g["style"], "question": q,
            "gold": "; ".join(g["gold_sections"]),
            "rank_dense": first_hit_rank(dense, g["gold_sections"]),
            "rank_bm25": first_hit_rank(lex, g["gold_sections"]),
            "rank_hybrid": first_hit_rank(hybrid, g["gold_sections"]),
        }
        for m, rr in rerankers.items():
            tag = "" if m == RERANK_MODEL else f"[{m.split('/')[-1]}]"
            reranked = rr.rerank(q, [dict(h) for h in hybrid], topk=len(hybrid))
            _, gate = evidence_good(q, reranked[:6])
            row[f"rank_rerank{tag}"] = first_hit_rank(reranked[:K], g["gold_sections"])
            row[f"rank_rrf{tag}"] = first_hit_rank(rrf_fuse(hybrid, reranked)[:K], g["gold_sections"])
            row[f"top1_rerank{tag}"] = section_key(reranked[0]["payload"]) if reranked else ""
            row[f"top1_rrf{tag}"] = section_key(rrf_fuse(hybrid, reranked)[0]["payload"]) if reranked else ""
            row[f"rerank_top{tag}"] = gate["rerank_top"]
            row[f"coverage{tag}"] = gate["coverage"]
        rows.append(row)

    ans_rows = [r for r in rows if r["answerable"]]
    names = {"dense": "dense", "bm25": "bm25", "hybrid": "hybrid", "rerank": "hybrid+rerank", "rrf": "hybrid+rrf"}
    retrieval = {}
    for col in [c for c in rows[0] if c.startswith("rank_")]:
        base, _, tag = col[5:].partition("[")
        retrieval[names[base] + (f"[{tag}" if tag else "")] = summarize([r[col] for r in ans_rows])
    by_style = {style: summarize([r["rank_rrf"] for r in ans_rows if r["style"] == style])
                for style in sorted({r["style"] for r in ans_rows})}

    grid_r = [round(x * 0.05, 2) for x in range(0, 21)]
    grid_c = [round(x * 0.05, 2) for x in range(0, 13)]
    gates, sweep = {}, []
    for m in rerank_models:
        tag = "" if m == RERANK_MODEL else f"[{m.split('/')[-1]}]"
        for ordering in ("rrf", "rerank"):
            # the gate always uses rerank scores; ordering decides which chunk reaches the LLM
            view = [{**r, "rank_rerank": r[f"rank_{ordering}{tag}"], "rerank_top": r[f"rerank_top{tag}"],
                     "coverage": r[f"coverage{tag}"]} for r in rows]
            s_m = [{"reranker": m, "ordering": ordering, **gate_outcomes(view, a, b)} for a in grid_r for b in grid_c]
            sweep += s_m
            gates[f"{m}|{ordering}"] = {
                "current": gate_outcomes(view, **CURRENT_GATE),
                "best": max(s_m, key=lambda x: (x["overall_accuracy"], x["answerable_correct"])),
            }
    current, best = gates[f"{RERANK_MODEL}|rrf"]["current"], gates[f"{RERANK_MODEL}|rrf"]["best"]

    OUT.mkdir(parents=True, exist_ok=True)
    metrics = {
        "n_questions": len(rows), "n_answerable": len(ans_rows), "n_chunks": len(chunks),
        "embed_model": EMBED_MODEL, "rerank_model": RERANK_MODEL,
        "retrieval": retrieval, "production_by_style": by_style,
        "gate_current": current, "gate_best": best,
        "gate_by_reranker": gates,
        "runtime_sec": round(time.time() - t0, 1),
    }
    (OUT / "retrieval_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    with open(OUT / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "gate_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0]))
        w.writeheader()
        w.writerows(sweep)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    misses = [r for r in ans_rows if r["rank_rrf"] != 1]
    print(f"\nTop-1 misses with production ordering, hybrid+rrf ({len(misses)}):")
    for r in misses:
        print(f"  {r['id']} | gold={r['gold']} | got={r['top1_rrf']} | rank={r['rank_rrf']} | {r['question']}")

    if args.check:
        th = json.loads(THRESHOLDS.read_text())
        got = {"hybrid+rrf.hit@1": retrieval["hybrid+rrf"]["hit@1"],
               "hybrid+rrf.mrr@10": retrieval["hybrid+rrf"]["mrr@10"]}
        failed = [f"{k}: {got[k]:.3f} < {v:.3f}" for k, v in th.items() if got[k] < v]
        if failed:
            print("\nREGRESSION:\n  " + "\n  ".join(failed))
            return 1
        print("\nAll retrieval thresholds met.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
