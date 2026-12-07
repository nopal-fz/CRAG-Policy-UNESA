from __future__ import annotations
from typing import List, Dict, Any, Optional, Tuple, TYPE_CHECKING

from src.retrieval.hybrid_retriever import dense_search, bm25_search, merge_hybrid, rrf_fuse
from src.utils.text_utils import content_keywords
from src.retrieval.reranker import Reranker
from langsmith import traceable

from src.tracing import query_only, slim_crag_output

if TYPE_CHECKING:  # avoid importing the Ollama client when query transform is off
    from src.retrieval.query_transform import QueryTransformer

def keyword_coverage(query: str, text: str) -> float:
    kws = content_keywords(query)
    if not kws:
        return 0.0
    t = text.lower()
    hit = sum(1 for k in kws if k in t)
    return hit / len(kws)

def evidence_good(
    question: str,
    reranked: List[Dict[str, Any]],
    min_rerank: float = 0.1,
    min_cov: float = 0.25,
) -> Tuple[bool, Dict[str, float]]:
    if not reranked:
        return False, {"rerank_top": 0.0, "coverage": 0.0}

    top_r = reranked[0].get("score_rerank", 0.0)
    joined = "\n".join([c["payload"]["text"] for c in reranked])
    cov = keyword_coverage(question, joined)

    ok = (top_r >= min_rerank) and (cov >= min_cov)
    return ok, {"rerank_top": float(top_r), "coverage": float(cov)}

@traceable(name="crag_retrieve", process_inputs=query_only, process_outputs=slim_crag_output)
def crag_retrieve(
    question: str,
    client,
    embedder,
    chunks_payload,
    bm25,
    reranker: Reranker,
    qt: Optional["QueryTransformer"],
    k_dense: int = 20,
    k_lex: int = 20,
    k_pool: int = 30,
    k_final: int = 6,
    min_rerank: float = 0.1,
    min_cov: float = 0.25,
    fusion: str = "rrf",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Retrieve evidence with a CRAG gate.

    The gate looks at cross-encoder scores. The returned chunks are ordered by
    reciprocal rank fusion of the hybrid and rerank rankings (fusion="rrf"), which
    beat rerank-only ordering on eval/golden_set.jsonl (hit@1 0.95 vs 0.78).
    Use fusion="rerank" for the old behaviour.
    """

    def order(pool: List[Dict[str, Any]], reranked: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if fusion != "rrf":
            return reranked[:k_final]
        rerank_score = {h["chunk_id"]: h["score_rerank"] for h in reranked}
        fused = [dict(h) for h in rrf_fuse(pool, reranked)[:k_final]]
        for h in fused:
            h["score_rerank"] = rerank_score.get(h["chunk_id"], 0.0)
        return fused

    variants = qt.transform(question, max_variants=6) if qt is not None else [question]
    debug: Dict[str, Any] = {"variants": variants, "attempts": []}

    # Try a few variants (normal)
    for v in variants[:3]:
        dense = dense_search(client, embedder, v, topk=k_dense)
        lex = bm25_search(bm25, chunks_payload, v, topk=k_lex)
        pool = merge_hybrid(dense, lex, topk=k_pool)
        reranked = reranker.rerank(question, [dict(h) for h in pool], topk=len(pool))
        top = order(pool, reranked)

        ok, metrics = evidence_good(question, reranked[:k_final], min_rerank=min_rerank, min_cov=min_cov)
        debug["attempts"].append({
            "variant": v,
            "pool_size": len(pool),
            "top_chunk_ids": [t["chunk_id"] for t in top],
            **metrics,
            "ok": ok,
        })
        if ok:
            return top, debug

    # Corrective: bigger k on best variant
    v = variants[0] if variants else question
    dense = dense_search(client, embedder, v, topk=max(40, k_dense))
    lex = bm25_search(bm25, chunks_payload, v, topk=max(40, k_lex))
    pool = merge_hybrid(dense, lex, topk=max(60, k_pool))
    reranked = reranker.rerank(question, [dict(h) for h in pool], topk=len(pool))
    top = order(pool, reranked)

    ok, metrics = evidence_good(question, reranked[:k_final], min_rerank=min_rerank, min_cov=min_cov)
    debug["attempts"].append({
        "variant": v + " (corrective: bigger k)",
        "pool_size": len(pool),
        "top_chunk_ids": [t["chunk_id"] for t in top],
        **metrics,
        "ok": ok,
    })

    if ok:
        return top, debug

    return [], debug