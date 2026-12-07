"""Load the Streamlit app headlessly and the retrieval stack, failing on any exception.

The page loads models lazily (on the first question), so this script also builds the
retrieval stack the same way the app does: PDF chunking, both models, in-memory
indexing and one retrieval. It never calls the LLM, so a dummy GROQ_API_KEY is enough.
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

app = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
at = AppTest.from_file(str(app), default_timeout=600)
at.run()
if at.exception:
    for e in at.exception:
        print(e.value, file=sys.stderr)
    sys.exit(1)
print("page loaded without errors")

sys.path.insert(0, str(app.parents[1]))
from qdrant_client import QdrantClient  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from eval.retrieval_eval import EMBED_MODEL, RERANK_MODEL, build_chunks  # noqa: E402
from src.indexing.index_qdrant import index_chunks  # noqa: E402
from src.retrieval.crag import crag_retrieve  # noqa: E402
from src.retrieval.hybrid_retriever import build_bm25  # noqa: E402
from src.retrieval.reranker import Reranker  # noqa: E402

chunks = build_chunks()
embedder = SentenceTransformer(EMBED_MODEL)
client = QdrantClient(location=":memory:")
index_chunks(client, embedder, chunks)
top, _ = crag_retrieve("Berapa lama maksimal cuti akademik?", client, embedder, chunks, build_bm25(chunks),
                       Reranker(RERANK_MODEL), qt=None, min_rerank=0, min_cov=0)
assert top, "retrieval returned nothing"
print(f"retrieval ok: top chunk {top[0]['payload'].get('section')}")

import gc
import resource

gc.collect()
peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
current_mb = next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmRSS")) / 1024
print(f"RSS now {current_mb:.0f} MB, peak {peak_mb:.0f} MB")
