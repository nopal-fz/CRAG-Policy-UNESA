"""Load the Streamlit app headlessly and fail on any exception.

Exercises PDF chunking, both models, in-memory indexing and LLM client setup.
It does not call the LLM, so a dummy GROQ_API_KEY is enough.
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
import gc
import resource

gc.collect()
peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
current_mb = next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmRSS")) / 1024
print(f"app loaded without errors; RSS now {current_mb:.0f} MB, peak {peak_mb:.0f} MB")
