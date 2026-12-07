"""LangSmith tracing helpers.

Every function decorated here is a no-op wrapper unless LANGSMITH_TRACING=true and
LANGSMITH_API_KEY are set, so local runs and the CPU eval are unaffected.
The process_* helpers keep traces small: hits are logged as chunk id, section and
scores instead of full chunk text and client objects.
"""
from __future__ import annotations

from typing import Any, Dict, List

SCORE_KEYS = ("score_dense", "score_lex", "score_hybrid", "score_rerank")


def slim_hit(hit: Dict[str, Any]) -> Dict[str, Any]:
    payload = hit.get("payload", {})
    out = {"chunk_id": hit.get("chunk_id"), "section": f"{payload.get('bab', '')} | {payload.get('section', '')}"}
    out.update({k: round(float(hit[k]), 4) for k in SCORE_KEYS if k in hit})
    return out


def slim_hits(hits: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"n": len(hits), "hits": [slim_hit(h) for h in hits]}


def query_only(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the query and size arguments, drop clients, models and candidate lists."""
    keep = ("query", "question", "topk", "k_final", "min_rerank", "min_cov")
    out = {k: v for k, v in inputs.items() if k in keep}
    if "candidates" in inputs:
        out["n_candidates"] = len(inputs["candidates"])
    return out


def slim_crag_output(output: Any) -> Dict[str, Any]:
    top, debug = output
    return {**slim_hits(top), "attempts": debug.get("attempts", [])}
