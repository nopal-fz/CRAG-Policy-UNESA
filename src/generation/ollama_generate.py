from __future__ import annotations

from typing import List, Dict, Any, Optional
import re
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Kamu adalah asisten pedoman akademik UNESA.\n"
     "TUGAS: EKSTRAK informasi dari KONTEXT, jangan menambah fakta baru.\n\n"
     "ATURAN KETAT:\n"
     "- Fokus HANYA pada topik: \"{section}\".\n"
     "- Semua langkah/ketentuan yang kamu tulis HARUS ada (tersurat) di KONTEXT.\n"
     "- Jangan membahas topik lain.\n"
     "- Output HARUS format JSON valid, TANPA teks lain.\n\n"
     "Skema JSON:\n"
     "{{\n"
     "  \"summary\": \"2-3 kalimat ringkas\",\n"
     "  \"steps\": [\"langkah 1\", \"langkah 2\", \"...\"],\n"
     "  \"notes\": [\"catatan opsional\"],\n"
     "  \"rujukan\": \"BAB – Section (hlm X–Y)\"\n"
     "}}\n\n"
     "Jika KONTEXT tidak memuat jawaban, output JSON berikut:\n"
     "{{\n"
     "  \"summary\": \"Tidak ditemukan di Pedoman Administrasi Akademik dan Kelulusan UNESA 2024.\",\n"
     "  \"steps\": [],\n"
     "  \"notes\": [],\n"
     "  \"rujukan\": \"\"\n"
     "}}"
    ),
    ("human",
     "Pertanyaan:\n{question}\n\n"
     "KONTEXT:\n{context}\n")
])


def _pick_top_payload(top_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not top_chunks:
        return {}
    # crag_retrieve already returns chunks in final order (RRF by default)
    return top_chunks[0]["payload"]


def _build_context(payload: Dict[str, Any]) -> str:
    if not payload:
        return ""
    header = (
        f"[{payload.get('chunk_id')}] "
        f"{payload.get('bab','')} – {payload.get('section','')} "
        f"(hlm {payload.get('page_start')}-{payload.get('page_end')})"
    )
    return header + "\n" + (payload.get("text", "") or "")


def _safe_json_extract(text: str) -> str:
    # ambil blok JSON pertama
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return m.group(0).strip() if m else ""


def _is_grounded(answer_text: str, context: str) -> bool:
    """
    Heuristic grounding check:
    - kalau output menyebut kata kunci yang tidak ada di context (mis. 'yudisium', 'registrasi'),
      anggap ngaco.
    """
    ctx = context.lower()
    a = answer_text.lower()

    # kata-kata “red flag” yang sering muncul saat LLM loncat topik
    red_flags = ["yudisium", "registrasi mahasiswa", "ktm", "kuota yudisium", "tefl", "toefl"]
    for rf in red_flags:
        if rf in a and rf not in ctx:
            return False

    return True


def _fallback_extractive(context: str, payload: Dict[str, Any]) -> str:
    """
    Kalau LLM ngaco, kita jawab dengan ekstraksi sederhana dari konteks:
    ambil baris yang terlihat seperti mekanisme/syarat (a., b., c., dst).
    """
    lines = [ln.strip() for ln in context.splitlines() if ln.strip()]
    picked = []
    for ln in lines:
        if re.match(r"^[a-z]\.\s+", ln):  # a. b. c.
            picked.append(re.sub(r"^[a-z]\.\s+", "", ln).strip())
    picked = picked[:8]

    ruj = f"{payload.get('bab','')} – {payload.get('section','')} (hlm {payload.get('page_start')}-{payload.get('page_end')})"
    if not picked:
        return "Tidak ditemukan di Pedoman Administrasi Akademik dan Kelulusan UNESA 2024."

    bullets = "\n".join([f"- {p}" for p in picked])
    return (
        "Berikut mekanisme/ketentuan yang tercantum di pedoman:\n"
        f"{bullets}\n\n"
        f"Rujukan: {ruj}."
    )


def _parse_answer_json(blob: str) -> tuple[str, List[str], List[str]]:
    """Read summary/steps/notes from the model's JSON.

    json.loads handles escaped quotes such as nilai \\"E\\" inside a string,
    which the old non-greedy regex cut off at the first quote. The regex path
    stays as a fallback for slightly malformed JSON and now respects escapes.
    """
    import json

    try:
        data = json.loads(blob)
        as_list = lambda v: [str(x).strip() for x in v] if isinstance(v, list) else []  # noqa: E731
        return str(data.get("summary", "")).strip(), as_list(data.get("steps")), as_list(data.get("notes"))
    except (ValueError, AttributeError):
        pass

    string = r'"((?:[^"\\]|\\.)*)"'
    unescape = lambda t: t.replace('\\"', '"').replace("\\n", "\n").strip()  # noqa: E731
    summary = re.search(r'"summary"\s*:\s*' + string, blob, flags=re.DOTALL)

    def items(key: str) -> List[str]:
        block = re.search(r'"' + key + r'"\s*:\s*\[(.*?)\]', blob, flags=re.DOTALL)
        return [unescape(x) for x in re.findall(string, block.group(1), flags=re.DOTALL)] if block else []

    return (unescape(summary.group(1)) if summary else ""), items("steps"), items("notes")


class OllamaAnswerer:
    def __init__(
        self,
        model: str = "qwen2.5:7b-instruct",
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        llm=None,
    ):
        # llm lets callers plug in any LangChain chat model (e.g. ChatGroq for eval)
        self.llm = llm if llm is not None else ChatOllama(model=model, base_url=base_url, temperature=temperature)
        self.chain = EXTRACT_PROMPT | self.llm

    def answer(self, question: str, top_chunks: List[Dict[str, Any]]) -> str:
        if not top_chunks:
            return "Tidak ditemukan di Pedoman Administrasi Akademik dan Kelulusan UNESA 2024."

        payload = _pick_top_payload(top_chunks)
        context = _build_context(payload)
        section = (payload.get("section") or "").strip() or "bagian yang relevan"
        start, end = payload.get("page_start"), payload.get("page_end")
        pages = f"hlm {start}" if start == end else f"hlm {start}-{end}"
        rujukan = f"{payload.get('bab','')} – {payload.get('section','')} ({pages})"

        if not context.strip():
            return "Tidak ditemukan di Pedoman Administrasi Akademik dan Kelulusan UNESA 2024."

        resp = self.chain.invoke({
            "question": question,
            "context": context,
            "section": section,
        }).content

        json_blob = _safe_json_extract(resp)
        if not json_blob:
            return _fallback_extractive(context, payload)

        # grounding check: kalau ada red flag yang tidak ada di context -> fallback
        if not _is_grounded(json_blob, context):
            return _fallback_extractive(context, payload)

        summary_txt, step_items, note_items = _parse_answer_json(json_blob)

        # Render final 2–5 kalimat + bullet
        out = []
        if summary_txt:
            out.append(summary_txt)

        if step_items:
            out.append("\n**Mekanisme/Prosedur:**")
            out.extend([f"- {s}" for s in step_items[:10]])

        if note_items:
            out.append("\n**Catatan:**")
            out.extend([f"- {n}" for n in note_items[:6]])

        out.append(f"\nRujukan: {rujukan}.")
        return "\n".join(out).strip()