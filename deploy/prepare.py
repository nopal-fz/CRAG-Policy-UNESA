"""Build-time setup for container images: chunk the PDF and cache both models.

Run from the repo root: python deploy/prepare.py
"""
import importlib.util
import json
from pathlib import Path

from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pages = load_script("ingest_pdf").extract_pages(str(ROOT / "data" / "pedoman-akademik-unesa-2024.pdf"))
chunks = load_script("chunk").chunk_pages(pages)
with open(ROOT / "data" / "chunks.jsonl", "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
print(f"wrote {len(chunks)} chunks")

SentenceTransformer("intfloat/multilingual-e5-small")
CrossEncoder("BAAI/bge-reranker-base")
print("models cached")
