from __future__ import annotations

import html
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st

try:
    import ollama
except ImportError:
    ollama = None

try:
    from pypdf import PdfReader
except ImportError:
    try:
        import PyPDF2
        PdfReader = PyPDF2.PdfReader
    except ImportError:
        PdfReader = None

try:
    from ddgs import DDGS
    _DDG_PKG = "ddgs"
except ImportError:
    try:
        from duckduckgo_search import DDGS
        _DDG_PKG = "duckduckgo-search"
    except ImportError:
        DDGS = None
        _DDG_PKG = None


# Model backend
# LLM_BACKEND=ollama (default): everything runs locally through Ollama.
# LLM_BACKEND=openai: chat goes to any OpenAI-compatible API (Groq, OpenRouter, ...)
#   and embeddings run on CPU with fastembed, so the app can be hosted without a GPU.
def _cfg(name: str, default: str = "") -> str:
    """Read a setting from the environment, then from Streamlit secrets."""
    value = os.getenv(name)
    if value:
        return value
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return default


LLM_BACKEND = _cfg("LLM_BACKEND", "ollama").strip().lower()
HOSTED = LLM_BACKEND == "openai"
LLM_BASE_URL = _cfg("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = _cfg("LLM_API_KEY", "")
HOSTED_LLM_MODEL = _cfg("LLM_MODEL", "openai/gpt-oss-20b")
HOSTED_EMBED_MODEL = _cfg("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
MAX_QUERIES_PER_SESSION = int(_cfg("MAX_QUERIES_PER_SESSION", "20"))

DEFAULT_EMBED_MODEL = HOSTED_EMBED_MODEL if HOSTED else "nomic-embed-text"
PREFERRED_LLM = ["llama3.2", "llama3.1", "llama3", "mistral", "qwen2.5", "phi3"]
TOP_K = 4
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
MAX_CONTEXT_CHARS = 8000
MAX_WEB_RESULTS = 3
WEB_RETRY_DELAY = 0.8
GRADES = ("CORRECT", "AMBIGUOUS", "INCORRECT")

SAMPLE_DOCUMENT_TITLE = "Acme Corp - Enterprise AI & Data Policy 2026.pdf"
SAMPLE_DOCUMENT_TEXT = """
Acme Corporation Enterprise AI Governance and Data Retention Policy (Revision 4.2, Q1 2026)

Section 1: Data Retention & Customer Interaction Logs
All prompts, inputs, and completions processed by internal LLM gateways are stored in encrypted cold storage for exactly 90 days. After 90 days, automated cryptographically verified purging routines permanently scrub conversation metadata and embeddings from all primary indices. Any audit requests regarding prompt interactions must be filed with the Legal Compliance Office within this 90-day retention window.

Section 2: Permitted Open-Source and Proprietary Model Architectures
Approved internal models for local deployment include Llama 3.2, Mistral-Small, and custom Qwen fine-tunes hosted within Acme's private on-premise Kubernetes clusters. Commercial frontier APIs (e.g. Claude, Gemini) may only be accessed via the centralized Enterprise API Broker with client-side Zero-Data-Retention (ZDR) agreements active. Direct unmonitored employee API keys to commercial AI providers are strictly prohibited.

Section 3: Fine-Tuning and Intellectual Property Guardrails
Customer proprietary codebases, confidential financial projections, and HR records are classified as Tier-4 Restricted Data and must NEVER be used for LoRA adaptation, model parameter fine-tuning, or vector indexing without explicit approval from the Chief Information Security Officer (CISO). External web search fallbacks in automated RAG pipelines must sanitize all internal hostnames and employee identifiers before dispatching queries to public search engines.
""".strip()


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def format_html_text(text: Any) -> str:
    """Safely escapes text for HTML and converts newlines to <br> to prevent CommonMark blank-line breakouts."""
    if not text:
        return ""
    return html.escape(str(text)).replace("\n", "<br>")


def format_answer(text: Any) -> str:
    """Like format_html_text, but keeps the model's **bold** and `code` markup."""
    out = format_html_text(text)
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"(?<![\w*])\*(?=\S)([^*<]+?)(?<=\S)\*(?![\w*])", r"<em>\1</em>", out)
    return re.sub(r"`([^`<]+)`", r"<code>\1</code>", out)


@st.cache_resource(show_spinner=False)
def _openai_client():
    from openai import OpenAI
    return OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)


@st.cache_resource(show_spinner="Loading embedding model...")
def _fastembed_model(name: str):
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=name)


NO_TOOLS_NOTE = (
    "You have no tools and cannot browse. Answer only from the text in the "
    "user's message, in plain prose."
)


def chat_completion(model: str, prompt: str, temperature: float) -> str:
    """One chat call, routed to Ollama or to an OpenAI-compatible API."""
    if HOSTED:
        # Some hosted models (gpt-oss on Groq) try to call a built-in search
        # tool on questions about current events. Say there are no tools, and
        # retry once if the API still rejects a tool call.
        messages = [
            {"role": "system", "content": NO_TOOLS_NOTE},
            {"role": "user", "content": prompt},
        ]
        for attempt in range(2):
            try:
                resp = _openai_client().chat.completions.create(
                    model=model, messages=messages, temperature=temperature,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                if attempt == 0 and "called a tool" in str(exc):
                    continue
                raise
    resp = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": temperature},
    )
    return (_get(_get(resp, "message", {}), "content", "") or "").strip()


def backend_ready() -> Tuple[bool, str]:
    if HOSTED:
        if not LLM_API_KEY:
            return False, "LLM_API_KEY is not set. Add it as a secret to use the hosted model."
        return True, ""
    if ollama is None:
        return False, "The ollama package is not installed. Run `pip install ollama`."
    return True, ""


@st.cache_data(ttl=20, show_spinner=False)
def list_ollama_models() -> List[str]:
    if HOSTED or ollama is None:
        return []
    try:
        resp = ollama.list()
        models = _get(resp, "models", []) or []
        names = []
        for m in models:
            name = _get(m, "model") or _get(m, "name")
            if name:
                names.append(name)
        return sorted(names)
    except Exception:
        return []


def pick_model(available: List[str], preferred: List[str]) -> Optional[str]:
    for candidate in preferred:
        for name in available:
            if name == candidate or name.split(":")[0] == candidate:
                return name
    return available[0] if available else None


def extract_text_from_pdf(uploaded_file) -> str:
    if PdfReader is None:
        raise RuntimeError("PDF reader library (pypdf or PyPDF2) is not installed.")
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        try:
            extracted = page.extract_text() or ""
        except Exception:
            extracted = ""
        if extracted:
            text += extracted + "\n"
    return text


def chunk_text(
    text: str,
    source_name: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    text = text.strip()
    if not text:
        return []
    step = max(1, chunk_size - chunk_overlap)
    n = len(text)
    chunks: List[Dict[str, Any]] = []
    start = 0
    cid = 0
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = text[start:end]
            for sep in ("\n\n", ". ", "! ", "? ", "\n", " "):
                idx = window.rfind(sep)
                if idx > chunk_size * 0.5:
                    end = start + idx + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append({
                "chunk_id": f"{source_name}::c{cid}",
                "source": source_name,
                "text": piece,
                "length": len(piece),
            })
            cid += 1
        if end >= n:
            break
        start += step
    return chunks


@st.cache_data(show_spinner=False, max_entries=10_000)
def get_embedding(text: str, model: str) -> List[float]:
    if HOSTED:
        vec = next(iter(_fastembed_model(model).embed([text])))
        return [float(x) for x in vec]
    resp = ollama.embeddings(model=model, prompt=text)
    return [float(x) for x in (_get(resp, "embedding", []) or [])]


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    a, b = np.array(v1), np.array(v2)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


class VectorStore:
    def __init__(self) -> None:
        self.records: List[Dict[str, Any]] = []

    def clear(self) -> None:
        self.records = []

    def add_chunks(self, chunks: List[Dict[str, Any]], embed_model: str, progress_cb=None) -> None:
        total = len(chunks)
        for i, c in enumerate(chunks):
            c["vector"] = get_embedding(c["text"], embed_model)
            self.records.append(c)
            if progress_cb:
                progress_cb(i + 1, total)

    def search(
        self, query: str, embed_model: str, top_k: int = TOP_K
    ) -> List[Tuple[Dict[str, Any], float]]:
        if not self.records:
            return []
        q_vec = get_embedding(query, embed_model)
        scored = [(item, cosine_similarity(q_vec, item["vector"])) for item in self.records]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    @property
    def size(self) -> int:
        return len(self.records)

    @property
    def sources(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for r in self.records:
            src = r.get("source", "unknown")
            out[src] = out.get(src, 0) + 1
        return out


@dataclass
class TraceStep:
    step_num: int
    kind: str
    title: str
    headline: str
    human_narrative: str
    tag: Optional[str] = None
    badge_type: str = "info"  # "success", "warning", "danger", "info", "purple"
    latency_s: float = 0.0
    details: Optional[str] = None


@dataclass
class CRAGResult:
    query: str
    grade: str
    reasoning: str
    retrieved: List[Tuple[Dict[str, Any], float]] = field(default_factory=list)
    rewritten_query: Optional[str] = None
    web_results: str = ""
    raw_web_items: List[Dict[str, str]] = field(default_factory=list)
    final_context: str = ""
    answer: str = ""
    shadow_answer: Optional[str] = None
    route: str = ""
    total_latency_s: float = 0.0
    trace: List[TraceStep] = field(default_factory=list)


GRADER_PROMPT = """You are a strict retrieval evaluator for a RAG system.

User question:
{query}

Retrieved context:
{context}

Decide whether the retrieved context contains enough factual information
to answer the question.

Grade meanings:
- CORRECT   : context fully contains the answer.
- AMBIGUOUS : context is on-topic but incomplete; the answer is partial.
- INCORRECT : context does not address the question at all.

Reply in this exact format, nothing else:

GRADE: <CORRECT|AMBIGUOUS|INCORRECT>
REASON: <one short sentence>"""


REWRITE_PROMPT = """Rewrite the question into a short, specific search-engine
query that will return better external results. Return only the rewritten
query, no explanation, no quotes.

Original question: {query}"""


FINAL_PROMPT_INTERNAL = (
    "You are a helpful assistant. Answer the question using ONLY the internal "
    "context below. Cite the chunk ids. If the context does not answer the "
    "question, say so plainly.\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"
)

FINAL_PROMPT_WEB = (
    "You are a helpful assistant. The internal knowledge base did not contain "
    "the answer, so the system retrieved external web results. Answer the "
    "question using ONLY the web results below. Mention that the answer came "
    "from an external source.\n\nWeb results:\n{context}\n\nQuestion: {query}\n\nAnswer:"
)

FINAL_PROMPT_FUSED = (
    "You are a helpful assistant. The internal knowledge base was incomplete, "
    "so the system combined internal context with external web results. Use "
    "both to answer the question. Clearly indicate which facts came from the "
    "internal documents and which came from the web.\n\n"
    "Internal context:\n{internal}\n\nWeb results:\n{web}\n\nQuestion: {query}\n\nAnswer:"
)

SHADOW_PROMPT = (
    "You are a helpful assistant. Answer the question using ONLY the context "
    "below, even if it does not fully address the question.\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"
)


def parse_grade(raw: str) -> Tuple[str, str]:
    text = raw.strip()
    grade = "AMBIGUOUS"
    reason = ""

    grade_match = re.search(r"GRADE\s*:\s*(CORRECT|AMBIGUOUS|INCORRECT)", text, re.IGNORECASE)
    if grade_match:
        grade = grade_match.group(1).upper()
    else:
        for g in GRADES:
            if re.search(rf"\b{g}\b", text, re.IGNORECASE):
                grade = g
                break

    reason_match = re.search(r"REASON\s*:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    if reason_match:
        reason = reason_match.group(1).strip().split("\n")[0]

    return grade, reason


def grade_context(query: str, context: str, llm_model: str) -> Tuple[str, str]:
    if not context.strip():
        return "INCORRECT", "No internal chunks were retrieved."
    prompt = GRADER_PROMPT.format(query=query, context=context)
    try:
        raw = chat_completion(llm_model, prompt, 0.0)
        return parse_grade(raw)
    except Exception as exc:
        return "AMBIGUOUS", f"Grader failed: {exc}"


def rewrite_query(query: str, llm_model: str) -> str:
    prompt = REWRITE_PROMPT.format(query=query)
    try:
        out = chat_completion(llm_model, prompt, 0.2)
        return out.strip("\"'`") or query
    except Exception:
        return query


def web_search(query: str) -> Tuple[str, List[Dict[str, str]]]:
    if DDGS is None:
        msg = (
            "External web search is unavailable. "
            f"Install `pip install {_DDG_PKG or 'ddgs'}` to enable it."
        )
        return msg, []

    last_err: Optional[str] = None
    results: List[Dict[str, Any]] = []
    for attempt in range(2):
        try:
            with DDGS() as client:
                results = list(client.text(query, max_results=MAX_WEB_RESULTS))
            if results:
                break
        except Exception as exc:
            last_err = str(exc)
        if attempt == 0:
            time.sleep(WEB_RETRY_DELAY)

    if not results:
        msg = f"No external results for '{query}'." + (f" ({last_err})" if last_err else "")
        return msg, []

    blocks = []
    raw_items: List[Dict[str, str]] = []
    for i, r in enumerate(results, 1):
        title = (r.get("title") or "").strip()
        body = (r.get("body") or r.get("snippet") or "").strip()
        url = (r.get("href") or r.get("url") or r.get("link") or "").strip()
        raw_items.append({"title": title, "body": body, "url": url, "index": str(i)})
        block = f"{i}. {title}\n   {body}"
        if url:
            block += f"\n   {url}"
        blocks.append(block)

    formatted = f"External results for '{query}':\n\n" + "\n\n".join(blocks)
    return formatted, raw_items


def build_internal_context(retrieved: List[Tuple[Dict[str, Any], float]]) -> str:
    blocks = []
    used = 0
    for chunk, _score in retrieved:
        block = f"[{chunk['chunk_id']}]\n{chunk['text']}"
        if used + len(block) > MAX_CONTEXT_CHARS:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


def generate(prompt: str, llm_model: str) -> str:
    try:
        return chat_completion(llm_model, prompt, 0.2)
    except Exception as exc:
        return f"Generation failed: {exc}"


def run_crag(
    query: str,
    vector_store: VectorStore,
    embed_model: str,
    llm_model: str,
    show_shadow: bool = False,
    on_step: Optional[Any] = None,
) -> CRAGResult:
    result = CRAGResult(query=query, grade="AMBIGUOUS", reasoning="")
    t_start = time.perf_counter()
    step_num = 1

    def emit(step: TraceStep) -> None:
        result.trace.append(step)
        if on_step:
            on_step(step)

    # 1. Retrieve
    t0 = time.perf_counter()
    retrieved = vector_store.search(query, embed_model, top_k=TOP_K)
    internal_context = build_internal_context(retrieved)
    result.retrieved = retrieved
    top_score = retrieved[0][1] if retrieved else 0.0

    emit(TraceStep(
        step_num=step_num,
        kind="retrieve",
        title="Retrieve passages",
        headline=f"Top {len(retrieved)} of {vector_store.size} chunks",
        human_narrative=(
            f"Your question was embedded with {embed_model} and compared with all {vector_store.size} "
            f"chunks by cosine similarity. The {len(retrieved)} closest passages were kept "
            f"(best match {top_score:.3f})."
        ),
        tag=f"{len(retrieved)} passages",
        badge_type="info",
        latency_s=time.perf_counter() - t0,
        details=f"Retrieved chunk IDs: {', '.join(c[0]['chunk_id'] for c in retrieved)}\n\nContext preview:\n" + internal_context[:500] + ("..." if len(internal_context) > 500 else ""),
    ))
    step_num += 1

    # 2. Grade
    if not retrieved:
        result.grade = "INCORRECT"
        result.reasoning = "Internal database is empty or yielded no semantic matches."
        emit(TraceStep(
            step_num=step_num,
            kind="grade",
            title="Grade the passages",
            headline="No passages to grade",
            human_narrative="Nothing was retrieved, so the passages were marked Incorrect and the question went to web search.",
            tag="Incorrect",
            badge_type="danger",
            latency_s=0.0,
            details=result.reasoning,
        ))
    else:
        t0 = time.perf_counter()
        grade, reason = grade_context(query, internal_context, llm_model)
        result.grade = grade
        result.reasoning = reason

        if grade == "CORRECT":
            human_msg = (
                "The grader found that the passages answer the question, so no web search was needed."
            )
            b_type = "success"
        elif grade == "AMBIGUOUS":
            human_msg = (
                f"The passages are on topic but incomplete: {reason.rstrip('.')}. "
                "The answer will combine them with web search results."
            )
            b_type = "warning"
        else:
            human_msg = (
                f"The passages don't answer this question: {reason.rstrip('.')}. "
                "They were set aside, and the answer will come from web search only."
            )
            b_type = "danger"

        emit(TraceStep(
            step_num=step_num,
            kind="grade",
            title="Grade the passages",
            headline=f"Verdict: {grade.capitalize()}",
            human_narrative=human_msg,
            tag=grade.capitalize(),
            badge_type=b_type,
            latency_s=time.perf_counter() - t0,
            details=f"Evaluator Rationale:\n{reason}\n\nEvaluator Prompt Context Inspected:\n{internal_context[:400]}...",
        ))
    step_num += 1

    # 3. Dynamic Route & Optional Web Fallback
    if result.grade == "CORRECT":
        result.route = "INTERNAL"
        result.final_context = internal_context
        final_prompt = FINAL_PROMPT_INTERNAL.format(context=internal_context, query=query)
        emit(TraceStep(
            step_num=step_num,
            kind="route",
            title="Choose the route",
            headline="Documents only",
            human_narrative="The answer is written from the retrieved passages, with citations to each one.",
            tag="Documents only",
            badge_type="success",
            latency_s=0.0,
            details="Only indexed document chunks were used. No web search ran.",
        ))
        step_num += 1
    else:
        # Rewrite
        t0 = time.perf_counter()
        rewritten = rewrite_query(query, llm_model)
        result.rewritten_query = rewritten
        emit(TraceStep(
            step_num=step_num,
            kind="rewrite",
            title="Rewrite the question for search",
            headline=f'"{rewritten}"',
            human_narrative=(
                "Questions written for a person often make poor search queries, so the model rewrote it "
                "as a short keyword query."
            ),
            tag="Rewritten",
            badge_type="purple",
            latency_s=time.perf_counter() - t0,
            details=f"Original Question:\n{query}\n\nRewritten Web Query:\n{rewritten}",
        ))
        step_num += 1

        # Web Search
        t0 = time.perf_counter()
        web_text, raw_items = web_search(rewritten)
        result.web_results = web_text
        result.raw_web_items = raw_items
        emit(TraceStep(
            step_num=step_num,
            kind="web",
            title="Search the web",
            headline=f"{len(raw_items)} results from DuckDuckGo",
            human_narrative=(
                f"The rewritten query was sent to DuckDuckGo, which returned {len(raw_items)} results."
            ),
            tag=f"{len(raw_items)} results",
            badge_type="purple",
            latency_s=time.perf_counter() - t0,
            details=web_text[:800] + ("..." if len(web_text) > 800 else ""),
        ))
        step_num += 1

        if result.grade == "AMBIGUOUS":
            result.route = "FUSED"
            result.final_context = (
                f"INTERNAL CONTEXT:\n{internal_context}\n\nEXTERNAL WEB CONTEXT:\n{web_text}"
            )
            final_prompt = FINAL_PROMPT_FUSED.format(
                internal=internal_context, web=web_text, query=query
            )
            emit(TraceStep(
                step_num=step_num,
                kind="route",
                title="Choose the route",
                headline="Documents and web",
                human_narrative=(
                    "The answer combines the document passages with the web results, and says which facts came from where."
                ),
                tag="Documents and web",
                badge_type="warning",
                latency_s=0.0,
                details="Fused Context:\nInternal chunks + DuckDuckGo search snippets combined into synthesis prompt.",
            ))
        else:
            result.route = "EXTERNAL"
            result.final_context = f"EXTERNAL WEB CONTEXT:\n{web_text}"
            final_prompt = FINAL_PROMPT_WEB.format(context=web_text, query=query)
            emit(TraceStep(
                step_num=step_num,
                kind="route",
                title="Choose the route",
                headline="Web only",
                human_narrative=(
                    "The document passages were off topic, so the answer uses web results only."
                ),
                tag="Web only",
                badge_type="danger",
                latency_s=0.0,
                details="External Context:\nInternal context rejected. Using external search snippets exclusively.",
            ))
        step_num += 1

    # 4. Generate Answer
    t0 = time.perf_counter()
    result.answer = generate(final_prompt, llm_model) or "(No response was generated by the model.)"
    answer_failed = result.answer.startswith("Generation failed")
    emit(TraceStep(
        step_num=step_num,
        kind="answer",
        title="Write the answer",
        headline="The model call failed" if answer_failed else "Answer written with sources",
        human_narrative=(
            f"The call to {llm_model} failed, so there is no answer." if answer_failed else
            f"{llm_model} wrote the answer from the context chosen above, and was told to use nothing else."
        ),
        tag="Failed" if answer_failed else "Done",
        badge_type="danger" if answer_failed else "success",
        latency_s=time.perf_counter() - t0,
        details=f"Synthesized Prompt ({len(final_prompt)} chars):\n" + final_prompt[:400] + "...",
    ))
    step_num += 1

    # 5. Shadow Generation (Standard RAG comparison)
    if show_shadow and result.grade != "CORRECT" and internal_context:
        t0 = time.perf_counter()
        shadow_prompt = SHADOW_PROMPT.format(context=internal_context, query=query)
        result.shadow_answer = generate(shadow_prompt, llm_model) or "(No shadow answer)"
        emit(TraceStep(
            step_num=step_num,
            kind="shadow",
            title="Uncorrected answer, for comparison",
            headline="What plain RAG would have said",
            human_narrative=(
                "The model also answered from the original passages with no grading, as a plain RAG system would. "
                "Compare it with the graded answer to see what the correction changed."
            ),
            tag="Comparison",
            badge_type="warning",
            latency_s=time.perf_counter() - t0,
            details=f"Naive Prompt Output:\n{result.shadow_answer}",
        ))

    result.total_latency_s = time.perf_counter() - t_start
    return result


st.set_page_config(
    page_title="Corrective RAG",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:ital,wght@0,400;0,500;0,700;0,800;1,400&display=swap');

:root {
    --ink: #18233A;
    --muted: #5B6577;
    --rule: #D8DEE8;
    --paper: #FFFFFF;
    --wash: #F3F5F8;
    --pass: #1F7A4D;
    --review: #A15C07;
    --fail: #B42318;
}

html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {
    font-family: 'Public Sans', system-ui, sans-serif !important;
}
.stApp { background: var(--paper); color: var(--ink); }
.block-container { max-width: 1080px; padding-top: 2.5rem; padding-bottom: 4rem; }
section[data-testid="stSidebar"] { background: var(--wash); border-right: 1px solid var(--rule); }
section[data-testid="stSidebar"] h3 { font-size: 0.95rem; font-weight: 700; color: var(--ink); margin: 1.4rem 0 0.4rem; }
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] p { color: var(--ink) !important; }

.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    border-radius: 4px; border: 1px solid var(--ink); background: var(--paper); color: var(--ink);
    font-weight: 500; box-shadow: none;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
    background: var(--wash); color: var(--ink); border-color: var(--ink);
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"], .stFormSubmitButton > button[kind="primary"] {
    background: var(--ink); color: var(--paper); border-color: var(--ink);
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primaryFormSubmit"]:hover {
    background: #26365A; color: var(--paper);
}
.stButton > button[kind="primary"] p, .stFormSubmitButton > button p { color: inherit !important; }
button:focus-visible { outline: 2px solid var(--ink) !important; outline-offset: 2px; }
div[data-testid="stForm"] { border: none; padding: 0; }
.stTextInput input { border-radius: 4px; border-color: var(--ink); font-size: 1.05rem; padding: 0.7rem 0.8rem; }

/* Header */
.app-title { font-size: 2.75rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; margin: 0 0 0.6rem; color: var(--ink); }
.app-lede { font-size: 1.1rem; line-height: 1.55; color: var(--muted); max-width: 62ch; margin: 0 0 0.5rem; }
.app-model { font-size: 0.85rem; color: var(--muted); margin: 0 0 2rem; }
.app-model strong { color: var(--ink); font-weight: 500; }

/* Route strip */
.route-strip { display: flex; align-items: stretch; border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); margin: 0 0 1.75rem; }
.route-label { padding: 0.85rem 1rem 0.85rem 0; color: var(--muted); font-size: 0.9rem; min-width: 11rem; }
.route-option { flex: 1; padding: 0.85rem 1rem; border-left: 1px solid var(--rule); color: var(--muted); font-size: 0.95rem; }
.route-option.on { color: var(--paper); font-weight: 700; }
.route-option.on.CORRECT { background: var(--pass); }
.route-option.on.AMBIGUOUS { background: var(--review); }
.route-option.on.INCORRECT { background: var(--fail); }

.examples-label { font-size: 0.9rem; color: var(--muted); margin: 0 0 0.4rem; }

/* Verdict */
.verdict { display: grid; grid-template-columns: minmax(14rem, auto) 1fr; gap: 0 2.5rem; align-items: baseline; margin: 2.25rem 0 0.75rem; }
.verdict-label { font-size: 0.9rem; color: var(--muted); grid-column: 1 / -1; margin-bottom: 0.2rem; }
.verdict-grade { font-size: 3.5rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1; }
.verdict-grade.CORRECT { color: var(--pass); }
.verdict-grade.AMBIGUOUS { color: var(--review); }
.verdict-grade.INCORRECT { color: var(--fail); }
.verdict-reason { font-size: 1.15rem; line-height: 1.5; color: var(--ink); max-width: 60ch; }
.facts { display: flex; flex-wrap: wrap; border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); margin: 1.25rem 0 2rem; }
.fact { padding: 0.75rem 1.5rem 0.75rem 0; margin-right: 1.5rem; border-right: 1px solid var(--rule); font-size: 0.95rem; color: var(--muted); }
.fact:last-child { border-right: none; }
.fact strong { color: var(--ink); font-weight: 700; font-variant-numeric: tabular-nums; }

/* Answers */
.answer h4, .compare h4 { font-size: 1rem; font-weight: 700; color: var(--ink); margin: 0 0 0.5rem; }
.answer-text { font-size: 1.08rem; line-height: 1.65; color: var(--ink); max-width: 70ch; }
.compare { padding-left: 1rem; border-left: 3px solid var(--rule); }
.compare.uncorrected { border-left-color: var(--fail); }
.compare.uncorrected .answer-text { color: var(--muted); }
.compare-note { font-size: 0.9rem; color: var(--muted); margin: 0 0 0.6rem; }

/* Steps */
.steps { list-style: none; margin: 0.5rem 0 0; padding: 0; counter-reset: step; }
.steps li.step { position: relative; list-style: none; padding: 0 0 1.4rem 2.4rem !important; border-left: 1px solid var(--rule); margin: 0 0 0 0.8rem !important; }
.steps li.step:last-child { border-left-color: transparent; }
.steps li.step::before { counter-increment: step; content: counter(step); position: absolute; left: -0.8rem; top: 0; width: 1.6rem; height: 1.6rem; border-radius: 50%;
    background: var(--paper); border: 1px solid var(--ink); color: var(--ink); font-size: 0.8rem; font-weight: 700; display: flex; align-items: center; justify-content: center; }
.step-head { display: flex; justify-content: space-between; gap: 1rem; align-items: baseline; }
.step-title { font-weight: 700; font-size: 1rem; color: var(--ink); }
.step-meta { font-size: 0.85rem; color: var(--muted); white-space: nowrap; font-variant-numeric: tabular-nums; }
.step-meta .tag { font-weight: 700; margin-right: 0.75rem; }
.tag.success { color: var(--pass); } .tag.warning { color: var(--review); } .tag.danger { color: var(--fail); } .tag.info, .tag.purple { color: var(--ink); }
.step-headline { font-size: 0.92rem; color: var(--muted); margin: 0.15rem 0 0.35rem; }
.step-text { font-size: 0.98rem; line-height: 1.55; color: var(--ink); max-width: 72ch; }
.step details { margin-top: 0.4rem; }
.step summary { cursor: pointer; font-size: 0.88rem; color: var(--ink); text-decoration: underline; text-underline-offset: 3px; }
.step details > div { margin-top: 0.5rem; padding: 0.75rem; background: var(--wash); font-size: 0.85rem; line-height: 1.5; color: var(--ink); white-space: normal; }

/* Passages and web results */
.row-item { padding: 0.9rem 0; border-bottom: 1px solid var(--rule); }
.row-meta { display: flex; justify-content: space-between; font-size: 0.85rem; color: var(--muted); margin-bottom: 0.35rem; font-variant-numeric: tabular-nums; }
.row-text { font-size: 0.95rem; line-height: 1.55; color: var(--ink); max-width: 75ch; }
.score-bar { height: 3px; background: var(--rule); margin-top: 0.6rem; max-width: 24rem; }
.score-bar > div { height: 3px; background: var(--ink); }
.row-title { font-weight: 700; color: var(--ink); margin-bottom: 0.25rem; }
.row-link { font-size: 0.85rem; color: var(--ink); word-break: break-all; }

/* Empty state */
.empty { border-top: 1px solid var(--rule); padding-top: 1.75rem; margin-top: 0.5rem; }
.empty h2 { font-size: 1.5rem; font-weight: 800; color: var(--ink); margin: 0 0 0.4rem; letter-spacing: -0.01em; }
.empty p { font-size: 1.05rem; color: var(--muted); max-width: 60ch; margin: 0 0 1.25rem; line-height: 1.55; }

@media (max-width: 760px) {
    .app-title { font-size: 2.1rem; }
    .route-strip { flex-direction: column; }
    .route-option { border-left: none; border-top: 1px solid var(--rule); }
    .verdict { grid-template-columns: 1fr; }
    .verdict-grade { font-size: 2.6rem; margin-bottom: 0.5rem; }
    .fact { border-right: none; }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# Initialize Session State
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()
if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "active_query" not in st.session_state:
    st.session_state.active_query = ""


available_models = list_ollama_models()
backend_ok, backend_error = backend_ready()
ollama_ok = backend_ok if HOSTED else (backend_ok and len(available_models) > 0)
default_llm = HOSTED_LLM_MODEL if HOSTED else (pick_model(available_models, PREFERRED_LLM) or "llama3.2")


# Sidebar Configuration
with st.sidebar:
    st.markdown("### Model")
    if HOSTED:
        llm_model = default_llm
        st.caption(f"Hosted model: {llm_model}")
    elif ollama_ok:
        llm_model = st.selectbox(
            "Ollama model",
            available_models,
            index=available_models.index(default_llm) if default_llm in available_models else 0,
            help="Used for grading, rewriting and answering.",
            key="select_llm_model",
        )
    else:
        llm_model = default_llm
        st.warning("No Ollama models found. Start Ollama with `ollama serve`.")

    embed_model = st.text_input(
        "Embedding model",
        value=DEFAULT_EMBED_MODEL,
        help="Embedding model used for vector representations (Ollama locally, fastembed when hosted).",
        key="input_embed_model",
    )

    st.markdown("### Documents")
    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Text-based PDFs work best.",
        key="uploader_pdfs",
    )

    sample_clicked = st.button("Load the sample policy", use_container_width=True, key="btn_sidebar_sample")

    st.markdown("### Chunking")
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        chunk_size = st.number_input("Chunk size", min_value=150, max_value=2000, value=CHUNK_SIZE, step=50, key="num_chunk_size")
    with col_c2:
        chunk_overlap = st.number_input("Overlap", min_value=0, max_value=500, value=CHUNK_OVERLAP, step=25, key="num_chunk_overlap")

    if chunk_overlap >= chunk_size:
        st.warning("Overlap clamped below chunk size.")
        chunk_overlap = max(0, chunk_size - 50)

    st.markdown("### Comparison")
    show_shadow = st.toggle(
        "Show the uncorrected answer",
        value=True,
        help="When the grader rejects the passages, also show what plain RAG would have answered from them.",
        key="toggle_shadow_benchmark",
    )

    st.markdown("### Index")
    process_clicked = st.button("Build index from uploads", type="primary", use_container_width=True, key="btn_process_index")

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("Clear index", use_container_width=True, key="btn_clear_index"):
            st.session_state.vector_store.clear()
            st.session_state.indexed_docs = []
            st.session_state.last_result = None
            st.rerun()
    with col_btn2:
        if st.button("Clear results", use_container_width=True, key="btn_clear_results"):
            st.session_state.last_result = None
            st.rerun()

    # Index Summary
    st.markdown("### Index contents")
    doc_count = len(st.session_state.indexed_docs)
    chunk_count = st.session_state.vector_store.size
    st.caption(f"{doc_count} document{'' if doc_count == 1 else 's'}")
    st.caption(f"{chunk_count} chunk{'' if chunk_count == 1 else 's'}")

    if st.session_state.vector_store.sources:
        with st.expander("Show sources"):
            for src, cnt in st.session_state.vector_store.sources.items():
                st.write(f"- `{src}`: {cnt} chunks")

    if not _DDG_PKG:
        st.error("Web search is unavailable. Install it with `pip install ddgs`.")


# Quick Demo Loader Action
if sample_clicked:
    chunks = chunk_text(SAMPLE_DOCUMENT_TEXT, SAMPLE_DOCUMENT_TITLE, chunk_size, chunk_overlap)
    with st.spinner("Indexing the sample policy..."):
        st.session_state.vector_store.clear()
        st.session_state.vector_store.add_chunks(chunks, embed_model)
        st.session_state.indexed_docs = [SAMPLE_DOCUMENT_TITLE]
        st.session_state.last_result = None
    st.success(f"Loaded the sample policy ({len(chunks)} chunks).")
    st.rerun()


# Header
model_line = (f"Running on <strong>{html.escape(llm_model)}</strong>" if ollama_ok
              else "No model connected")
st.markdown(
    '<h1 class="app-title">Corrective RAG</h1>'
    '<p class="app-lede">Ask a question. Before answering, a grader checks whether the retrieved passages '
    'actually cover it, then answers from your documents, the web, or both.</p>'
    f'<p class="app-model">{model_line}</p>',
    unsafe_allow_html=True,
)


if not ollama_ok:
    if HOSTED:
        st.error(backend_error)
    else:
        st.error(
            "Cannot connect to Ollama, or no models are installed. "
            "Please launch `ollama serve` and pull a model such as `ollama pull llama3.2` and `ollama pull nomic-embed-text`."
        )
    st.stop()


# Document Ingestion Handler
if process_clicked:
    if not uploaded_files:
        st.warning("Upload at least one PDF, or load the sample policy.")
    else:
        all_chunks: List[Dict[str, Any]] = []
        indexed_names: List[str] = []

        extract_progress = st.progress(0.0, text="Extracting text from PDF files...")
        for i, uf in enumerate(uploaded_files):
            try:
                raw_text = extract_text_from_pdf(uf)
                if raw_text.strip():
                    doc_chunks = chunk_text(raw_text, uf.name, chunk_size, chunk_overlap)
                    all_chunks.extend(doc_chunks)
                    indexed_names.append(uf.name)
                else:
                    st.warning(f"File '{uf.name}' contained no extractable text.")
            except Exception as exc:
                st.error(f"Error reading '{uf.name}': {exc}")
            extract_progress.progress((i + 1) / len(uploaded_files))
        extract_progress.empty()

        if not all_chunks:
            st.error("No text could be extracted from these PDFs. Scanned PDFs need OCR first.")
        else:
            embed_progress = st.progress(0.0, text="Embedding chunks...")

            def _cb(done: int, total: int) -> None:
                embed_progress.progress(done / total, text=f"Embedding chunk {done} of {total}...")

            st.session_state.vector_store.clear()
            try:
                st.session_state.vector_store.add_chunks(all_chunks, embed_model, _cb)
            except Exception as exc:
                embed_progress.empty()
                st.error(f"Embedding failed: {exc}." + ("" if HOSTED else f" Please verify `ollama pull {embed_model}` is installed."))
                st.stop()

            embed_progress.empty()
            st.session_state.indexed_docs = indexed_names
            st.session_state.last_result = None
            st.success(f"Indexed {len(all_chunks)} chunks from {len(indexed_names)} documents.")
            st.rerun()


has_index = st.session_state.vector_store.size > 0


ROUTE_NAMES = {"INTERNAL": "Documents only", "FUSED": "Documents and web", "EXTERNAL": "Web only"}


def render_decision_flow(result: Optional[CRAGResult] = None):
    """The three possible routes, with the one this question took filled in."""
    grade = result.grade if result else ""
    route = result.route if result else ""
    options = "".join(
        f'<div class="route-option {"on " + html.escape(grade) if key == route else ""}">{name}</div>'
        for key, name in ROUTE_NAMES.items()
    )
    label = "Route for this question" if result else "Possible routes"
    st.markdown(f'<div class="route-strip"><div class="route-label">{label}</div>{options}</div>', unsafe_allow_html=True)


def render_verdict(result: CRAGResult):
    top_score = result.retrieved[0][1] if result.retrieved else 0.0
    reason = format_html_text(result.reasoning or "The grader gave no reason.")
    st.markdown(
        f'<div class="verdict">'
        f'<div class="verdict-label">Grader verdict on the retrieved passages</div>'
        f'<div class="verdict-grade {html.escape(result.grade)}">{html.escape(result.grade.capitalize())}</div>'
        f'<div class="verdict-reason">{reason}</div>'
        f'</div>'
        f'<div class="facts">'
        f'<div class="fact">Route <strong>{ROUTE_NAMES.get(result.route, html.escape(result.route))}</strong></div>'
        f'<div class="fact"><strong>{len(result.retrieved)}</strong> passages, best match <strong>{top_score:.3f}</strong></div>'
        f'<div class="fact">Total time <strong>{result.total_latency_s:.2f} s</strong></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_human_trace_timeline(trace: List[TraceStep], container=None):
    """Renders each pipeline step as a numbered list item."""
    items = []
    for step in trace:
        dur = f"{step.latency_s:.2f} s" if step.latency_s >= 0.01 else "under 0.01 s"
        tag = f'<span class="tag {html.escape(step.badge_type)}">{html.escape(step.tag)}</span>' if step.tag else ""
        details = (
            f'<details><summary>Show evidence</summary><div>{format_html_text(step.details)}</div></details>'
            if step.details else ""
        )
        items.append(
            f'<li class="step">'
            f'<div class="step-head"><span class="step-title">{html.escape(step.title)}</span>'
            f'<span class="step-meta">{tag}{dur}</span></div>'
            f'<div class="step-headline">{html.escape(step.headline)}</div>'
            f'<div class="step-text">{format_html_text(step.human_narrative)}</div>'
            f'{details}'
            f'</li>'
        )
    full_html = f'<ol class="steps">{"".join(items)}</ol>'
    if container is not None:
        container.markdown(full_html, unsafe_allow_html=True)
    else:
        st.markdown(full_html, unsafe_allow_html=True)


if has_index:
    render_decision_flow(st.session_state.last_result)

    st.markdown('<div class="examples-label">Try an example, or ask your own question</div>', unsafe_allow_html=True)
    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        if st.button("In the policy: data retention", use_container_width=True, help="Expected verdict: Correct. Answered from the document.", key="btn_preset_correct"):
            st.session_state.active_query = "What is the exact data retention period for AI interactions and logs?"
            st.rerun()
    with col_p2:
        if st.button("Partly in the policy: approved models", use_container_width=True, help="Expected verdict: Ambiguous. Answered from the document plus web results.", key="btn_preset_ambiguous"):
            st.session_state.active_query = "What models are permitted internally and what are the best practices for Llama 3.2 deployment?"
            st.rerun()
    with col_p3:
        if st.button("Not in the policy: Apple's market cap", use_container_width=True, help="Expected verdict: Incorrect. Answered from web results only.", key="btn_preset_incorrect"):
            st.session_state.active_query = "What is the current market cap of Apple and latest tech earnings news?"
            st.rerun()

    with st.form("crag_query_form", clear_on_submit=False):
        user_query = st.text_input(
            "Your question",
            value=st.session_state.active_query,
            placeholder="Ask about the document, or about anything else",
            label_visibility="collapsed",
        )
        col_submit, col_hint = st.columns([1, 4])
        with col_submit:
            submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)
        with col_hint:
            st.caption("Press Enter to ask.")

    if submitted and user_query.strip() and HOSTED and st.session_state.get("query_count", 0) >= MAX_QUERIES_PER_SESSION:
        st.warning(f"This public demo allows {MAX_QUERIES_PER_SESSION} questions per session. Clone the repo to run it without limits.")
        submitted = False

    if submitted and user_query.strip():
        st.session_state.query_count = st.session_state.get("query_count", 0) + 1
        st.session_state.active_query = user_query
        st.session_state.last_result = None

        trace_slot = st.empty()
        live_steps: List[TraceStep] = []

        def _step_callback(step: TraceStep):
            live_steps.append(step)
            render_human_trace_timeline(live_steps, trace_slot)

        with st.spinner("Retrieving, grading and answering..."):
            res = run_crag(
                query=user_query,
                vector_store=st.session_state.vector_store,
                embed_model=embed_model,
                llm_model=llm_model,
                show_shadow=show_shadow,
                on_step=_step_callback,
            )

        st.session_state.last_result = res
        trace_slot.empty()
        st.rerun()

    if st.session_state.last_result:
        res: CRAGResult = st.session_state.last_result
        model_failed = (res.reasoning or "").startswith("Grader failed") or (res.answer or "").startswith("Generation failed")

        if model_failed:
            detail = res.reasoning if (res.reasoning or "").startswith("Grader failed") else res.answer
            st.error(
                f"The model call failed, so there is no verdict or answer for this question. {detail}\n\n"
                "If you run this app, check the LLM_MODEL and LLM_API_KEY settings."
            )
        else:
            render_verdict(res)

        if model_failed:
            pass
        elif res.shadow_answer:
            col_crag, col_shadow = st.columns(2, gap="large")
            with col_crag:
                st.markdown(
                    f'<div class="compare"><h4>With grading</h4>'
                    f'<p class="compare-note">Answered from: {ROUTE_NAMES.get(res.route, html.escape(res.route))}</p>'
                    f'<div class="answer-text">{format_answer(res.answer)}</div></div>',
                    unsafe_allow_html=True,
                )
            with col_shadow:
                st.markdown(
                    f'<div class="compare uncorrected"><h4>Without grading</h4>'
                    f'<p class="compare-note">Plain RAG, answered from the same weak passages</p>'
                    f'<div class="answer-text">{format_answer(res.shadow_answer)}</div></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                f'<div class="answer"><h4>Answer</h4><div class="answer-text">{format_answer(res.answer)}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
        tab_trace, tab_chunks, tab_rewrite, tab_context, tab_json = st.tabs([
            "Steps",
            "Retrieved passages",
            "Web search",
            "Context sent to the model",
            "JSON export",
        ])

        with tab_trace:
            render_human_trace_timeline(res.trace)

        with tab_chunks:
            if res.retrieved:
                for chunk, score in res.retrieved:
                    pct = max(0.0, min(100.0, score * 100))
                    st.markdown(
                        f'<div class="row-item">'
                        f'<div class="row-meta"><span>{html.escape(chunk.get("chunk_id", "chunk"))}</span><span>Similarity {score:.3f}</span></div>'
                        f'<div class="row-text">{format_html_text(chunk.get("text", ""))}</div>'
                        f'<div class="score-bar"><div style="width:{pct:.1f}%"></div></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No passages were retrieved for this question.")

        with tab_rewrite:
            col_rw1, col_rw2 = st.columns(2)
            with col_rw1:
                st.markdown("**Your question**")
                st.write(res.query)
            with col_rw2:
                st.markdown("**Search query sent to the web**")
                if res.rewritten_query:
                    st.write(res.rewritten_query)
                else:
                    st.caption("No web search. The grader marked the passages Correct.")

            if res.raw_web_items:
                for item in res.raw_web_items:
                    url = item.get("url", "")
                    link_html = f'<a class="row-link" href="{html.escape(url)}" target="_blank" rel="noopener">{html.escape(url)}</a>' if url else ""
                    st.markdown(
                        f'<div class="row-item">'
                        f'<div class="row-title">{html.escape(item.get("title", "Web result"))}</div>'
                        f'<div class="row-text">{format_html_text(item.get("body", ""))}</div>'
                        f'{link_html}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            elif res.web_results:
                st.text_area("Web results", res.web_results, height=200)

        with tab_context:
            st.text_area("Context sent to the model", res.final_context or "(No context)", height=280)

        with tab_json:
            audit_dict = {
                "query": res.query,
                "grade": res.grade,
                "route": res.route,
                "reasoning": res.reasoning,
                "rewritten_query": res.rewritten_query,
                "total_latency_seconds": round(res.total_latency_s, 4),
                "chunks_retrieved_count": len(res.retrieved),
                "retrieved_chunks": [
                    {"chunk_id": c[0]["chunk_id"], "score": round(c[1], 4), "text": c[0]["text"][:150] + "..."}
                    for c in res.retrieved
                ],
                "trace": [asdict(t) for t in res.trace],
            }
            st.json(audit_dict)
            st.download_button(
                "Download JSON",
                data=json.dumps(audit_dict, indent=2),
                file_name="crag_audit_trace.json",
                mime="application/json",
                key="btn_download_audit_json",
            )

else:
    st.markdown(
        '<div class="empty">'
        '<h2>Load a document to start</h2>'
        '<p>Use the sample AI policy from a fictional company, Acme Corp, or upload your own PDFs in the sidebar.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    col_demo_c, _ = st.columns([1, 3])
    with col_demo_c:
        if st.button("Load the sample policy", type="primary", use_container_width=True, key="btn_load_demo_empty"):
            chunks = chunk_text(SAMPLE_DOCUMENT_TEXT, SAMPLE_DOCUMENT_TITLE, chunk_size, chunk_overlap)
            with st.spinner("Indexing the sample policy..."):
                st.session_state.vector_store.clear()
                st.session_state.vector_store.add_chunks(chunks, embed_model)
                st.session_state.indexed_docs = [SAMPLE_DOCUMENT_TITLE]
                st.session_state.last_result = None
            st.rerun()
