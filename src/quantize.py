"""Optional int8 dynamic quantization for CPU hosting with tight memory limits.

Enabled with CRAG_QUANTIZE=1. Only nn.Linear layers are quantized, which cuts the
weights of both transformer models roughly 4x and usually speeds up CPU inference.
"""
from __future__ import annotations

import os

import torch


def quantize_enabled() -> bool:
    return os.getenv("CRAG_QUANTIZE", "0").strip().lower() in {"1", "true", "yes"}


def quantize_linear(module: torch.nn.Module) -> torch.nn.Module:
    # inplace avoids keeping a full-precision copy alive next to the quantized one
    module.eval()
    with torch.no_grad():
        return torch.quantization.quantize_dynamic(module, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)


def maybe_quantize_embedder(embedder):
    """Quantize the transformer inside a SentenceTransformer in place."""
    if quantize_enabled():
        first = embedder[0]
        first.auto_model = quantize_linear(first.auto_model)
    return embedder
