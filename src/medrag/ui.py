"""Streamlit chat front end. Talks to the FastAPI service at API_URL."""

from __future__ import annotations

import html
import os
import re
import time

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
REPO_URL = "https://github.com/manujsingh007/medical-rag-qdrant"
EXAMPLES = [
    ("🧠", "What can trigger a migraine attack?"),
    ("❤️", "How can I lower my blood pressure naturally?"),
    ("😴", "Why can't I fall asleep at night?"),
    ("💧", "What helps prevent kidney stones from coming back?"),
]
USER_AVATAR = "🙂"
GUIDE_AVATAR = "🧑‍⚕️"
STATUS_HTML = (
    '<div class="status"><span class="dot" style="background:{color}"></span>{label}</div>'
)
_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

st.set_page_config(page_title="Health Guide · MedlinePlus", page_icon="🩺", layout="centered")

PLUS_PATTERN = (
    "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='72' height='72'%3E"
    "%3Cpath d='M33 27h6v6h6v6h-6v6h-6v-6h-6v-6h6z' fill='%230E9384' fill-opacity='0.035'/%3E"
    '%3C/svg%3E")'
)

st.markdown(
    """
<style>
  .stApp, [data-testid="stAppViewContainer"] {
    background-color: #F4FAF9;
    background-image:
      radial-gradient(circle at 8% 0%, rgba(14,147,132,.12), transparent 38%),
      radial-gradient(circle at 95% 8%, rgba(56,189,248,.12), transparent 34%),
      radial-gradient(circle at 50% 100%, rgba(251,146,140,.08), transparent 40%),
      PLUS_PATTERN;
  }
  [data-testid="stHeader"] {background: transparent;}
  [data-testid="stSidebar"] {background: #FFFFFF; border-right: 1px solid #DCEFEB;}
  .block-container {padding-top: 2rem; max-width: 860px;}
  #MainMenu, footer {visibility: hidden;}

  .hero {position: relative; overflow: hidden; display: flex; gap: 1.4rem; align-items: center;
         padding: 1.6rem 1.8rem 2.2rem; border-radius: 22px; margin-bottom: 1.4rem;
         background: #FFFFFF; border: 1px solid #DCEFEB;
         box-shadow: 0 10px 30px -12px rgba(14,147,132,.25);}
  .hero-text {flex: 1;}
  .hero .eyebrow {color: #0E9384; font-weight: 700; font-size: .8rem; letter-spacing: .08em;
                  text-transform: uppercase; margin-bottom: .3rem;}
  .hero h1 {font-size: 1.85rem; line-height: 1.2; margin: 0 0 .5rem 0; color: #12312D;
            letter-spacing: -.01em;}
  .hero p {color: #4B5B6B; margin: 0 0 .9rem 0; font-size: 1rem; line-height: 1.55;}
  .hero-art {flex: 0 0 150px;}
  .ecg {position: absolute; left: 0; right: 0; bottom: 0; height: 34px; opacity: .55;}
  .trust {display: inline-flex; align-items: center; gap: .3rem; font-size: .78rem;
          padding: .25rem .7rem; margin: 0 .4rem .35rem 0; border-radius: 999px;
          background: #EAF7F4; color: #0B6B61; border: 1px solid #CDEBE5;}

  .section-label {color: #4B5B6B; font-size: .9rem; font-weight: 600; margin: .2rem 0 .6rem;}
  .stButton > button {background: #FFFFFF; border: 1px solid #DCEFEB; border-radius: 14px;
                      color: #1F2A37; padding: .7rem 1rem; text-align: left;
                      box-shadow: 0 2px 6px -3px rgba(15,23,42,.12);}
  .stButton > button:hover {border-color: #0E9384; color: #0E9384; background: #F2FBF9;}

  [data-testid="stChatMessage"] {background: #FFFFFF; border: 1px solid #E3F1EE;
                                 border-radius: 18px; padding: 1rem 1.1rem;
                                 box-shadow: 0 6px 18px -12px rgba(15,23,42,.25);}

  .cite {display: inline-flex; align-items: center; justify-content: center;
         min-width: 1.15rem; height: 1.15rem; padding: 0 .28rem; margin: 0 .08rem;
         font-size: .68rem; font-weight: 700; border-radius: 6px; vertical-align: super;
         background: #D9F2EE; color: #0B6B61 !important; text-decoration: none !important;}
  .cite:hover {background: #0E9384; color: #FFFFFF;}

  .meta {color: #6B7C8F; font-size: .78rem; margin-top: .3rem;}

  .src {border: 1px solid #E3F1EE; border-radius: 14px; padding: .85rem 1rem;
        margin-bottom: .6rem; background: #FBFEFD; scroll-margin-top: 80px;}
  .src.cited {border-color: #9ED9CF; background: #F4FBF9;}
  .src-head {display: flex; align-items: center; gap: .55rem; margin-bottom: .35rem;}
  .src-num {font-weight: 700; font-size: .75rem; color: #FFFFFF; background: #0E9384;
            border-radius: 7px; padding: .05rem .45rem;}
  .src:not(.cited) .src-num {background: #94A3B8;}
  .src-title {font-weight: 600; color: #12312D;}
  .src-tag {font-size: .68rem; color: #0B6B61; background: #D9F2EE; border-radius: 999px;
            padding: .05rem .5rem;}
  .src-text {color: #4B5B6B; font-size: .87rem; line-height: 1.5;}
  .bar {height: 4px; border-radius: 4px; background: #E6EEF0; margin: .45rem 0 .4rem;}
  .bar > div {height: 4px; border-radius: 4px; background: linear-gradient(90deg,#0E9384,#38BDF8);}
  .src a {font-size: .8rem; color: #0E9384; text-decoration: none; font-weight: 600;}

  .status {display: flex; align-items: center; gap: .5rem; font-weight: 600; color: #12312D;}
  .dot {width: .55rem; height: .55rem; border-radius: 50%; box-shadow: 0 0 0 3px rgba(34,197,94,.15);}
  .kv {display: flex; justify-content: space-between; font-size: .84rem; padding: .25rem 0;
       border-bottom: 1px dashed #E3EEF0;}
  .kv span:first-child {color: #6B7C8F;}
  .emergency {background: #FFF4F2; border: 1px solid #FBD5CF; color: #9A3412;
              border-radius: 12px; padding: .6rem .8rem; font-size: .82rem; line-height: 1.4;}
</style>
""".replace("PLUS_PATTERN", PLUS_PATTERN),
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ helpers


@st.cache_data(ttl=15, show_spinner=False)
def fetch_health() -> dict | None:
    try:
        response = httpx.get(f"{API_URL}/health", timeout=3)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError:
        return None


def ask_api(question: str, top_k: int) -> dict:
    started = time.perf_counter()
    response = httpx.post(f"{API_URL}/ask", json={"question": question, "top_k": top_k}, timeout=90)
    response.raise_for_status()
    data = response.json()
    data["latency_s"] = time.perf_counter() - started
    return data


def render_answer(text: str, msg_id: int) -> str:
    """Escape model output, then turn [1] / [2, 3] into small links to the source cards."""

    def link(match: re.Match) -> str:
        numbers = [n.strip() for n in match.group(1).split(",")]
        return "".join(f'<a class="cite" href="#src-{msg_id}-{n}">{n}</a>' for n in numbers)

    return _CITE_RE.sub(link, html.escape(text, quote=False))


def _snippet(text: str, limit: int = 320) -> str:
    """One flat, escaped line: blank lines inside raw HTML would break the card."""
    flat = ""
    for part in (p.strip() for p in text.split("\n\n") if p.strip()):
        is_item = part.startswith("- ")
        part = part.removeprefix("- ")
        if not flat:
            flat = part
        elif is_item and not flat.endswith(":"):
            flat += " · " + part
        else:
            flat += ("" if flat.endswith((".", ":", "!", "?")) else ".") + " " + part
    if len(flat) > limit:
        flat = flat[:limit].rsplit(" ", 1)[0] + " …"
    return html.escape(flat)


def render_sources(sources: list[dict], msg_id: int, expanded: bool) -> None:
    cited = sum(s["cited"] for s in sources)
    label = f"📚 {len(sources)} sources" + (f" · {cited} cited" if cited else "")
    with st.expander(label, expanded=expanded):
        for s in sources:
            snippet = _snippet(s["text"])
            relevance = max(0.0, min(1.0, s["score"]))
            st.markdown(
                f"""
<div class="src {"cited" if s["cited"] else ""}" id="src-{msg_id}-{s["number"]}">
  <div class="src-head">
    <span class="src-num">{s["number"]}</span>
    <span class="src-title">{html.escape(s["title"])}</span>
    {'<span class="src-tag">cited</span>' if s["cited"] else ""}
  </div>
  <div class="bar"><div style="width:{relevance * 100:.0f}%"></div></div>
  <div class="src-text">{snippet}</div>
  <a href="{html.escape(s["url"])}" target="_blank">Read on MedlinePlus ↗</a>
</div>""",
                unsafe_allow_html=True,
            )


def render_assistant(msg: dict, msg_id: int, latest: bool = False) -> None:
    data = msg["data"]
    if data.get("error"):
        st.warning("The language model could not answer, so only the sources are shown.")
        st.caption(data["error"])
    elif data["mode"] == "retrieval_only":
        st.info("Running without a language model (no GEMINI_API_KEY). Showing sources only.")
    else:
        st.markdown(render_answer(data["answer"], msg_id), unsafe_allow_html=True)
    st.markdown(
        f'<div class="meta">⏱ {data["latency_s"]:.1f}s · {len(data["sources"])} sources retrieved'
        "</div>",
        unsafe_allow_html=True,
    )
    if data["sources"]:
        render_sources(data["sources"], msg_id, expanded=latest)


# ------------------------------------------------------------------ sidebar

health = fetch_health()
with st.sidebar:
    st.markdown("### 🩺 Health Guide")
    st.markdown(
        '<div class="emergency">🚑 <b>In an emergency</b>, call <b>112</b> (Europe) or '
        "<b>911</b> (US). This guide explains health topics; it does not replace a doctor."
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("#### System status")
    if health:
        st.markdown(
            STATUS_HTML.format(color="#22C55E", label="API online"),
            unsafe_allow_html=True,
        )
        rows = {
            "Mode": "RAG + LLM" if health["mode"] == "generated" else "Retrieval only",
            "LLM": health.get("llm_model") or "—",
            "Embeddings": health["embedding_model"].split("/")[-1],
            "Indexed chunks": f"{health['indexed_chunks']:,}",
            "Vector DB": "Qdrant",
        }
        st.markdown(
            "".join(
                f'<div class="kv"><span>{k}</span><span>{v}</span></div>' for k, v in rows.items()
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            STATUS_HTML.format(color="#EF4444", label="API offline"),
            unsafe_allow_html=True,
        )
        st.caption(f"Could not reach {API_URL}")

    st.markdown("#### Settings")
    top_k = st.slider("Sources to retrieve", 1, 10, 5)
    if st.button("🗑️ New conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("#### About this project")
    st.caption(
        "Retrieval-augmented generation over ~1,000 MedlinePlus health topics. "
        "Answers are grounded in the retrieved passages and cite them."
    )
    st.markdown(f"[View source on GitHub ↗]({REPO_URL})")


# ------------------------------------------------------------------ main

HEART_ART = """
<svg viewBox="0 0 160 140" width="150" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <circle cx="80" cy="70" r="64" fill="#EAF7F4"/>
  <circle cx="80" cy="70" r="48" fill="#D9F2EE"/>
  <path d="M80 104 C 52 84, 40 70, 40 56 C 40 44, 50 36, 61 36 C 69 36, 76 41, 80 48
           C 84 41, 91 36, 99 36 C 110 36, 120 44, 120 56 C 120 70, 108 84, 80 104 Z"
        fill="#0E9384"/>
  <polyline points="48,66 64,66 70,56 78,80 86,50 92,66 112,66" fill="none"
            stroke="#FFFFFF" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
  <g fill="#FB928C"><rect x="128" y="22" width="6" height="18" rx="2"/>
    <rect x="122" y="28" width="18" height="6" rx="2"/></g>
  <g fill="#38BDF8" opacity=".7"><rect x="22" y="104" width="5" height="14" rx="2"/>
    <rect x="17.5" y="108.5" width="14" height="5" rx="2"/></g>
</svg>"""

ECG_LINE = """
<svg class="ecg" viewBox="0 0 800 34" preserveAspectRatio="none" aria-hidden="true">
  <polyline fill="none" stroke="#0E9384" stroke-width="1.6" stroke-opacity=".35"
    points="0,22 250,22 262,22 270,10 280,32 292,4 302,22 330,22 560,22 572,22 580,12
            590,30 600,6 610,22 640,22 800,22"/>
</svg>"""

st.markdown(
    f"""
<div class="hero">
  <div class="hero-text">
    <div class="eyebrow">Your health guide</div>
    <h1>Hello! 👋 How can I help you today?</h1>
    <p>Tell me about a symptom, a condition or a treatment in your own words. I'll explain it
       in plain language using trusted MedlinePlus information, and show you exactly where
       every fact comes from.</p>
    <span class="trust">✔ U.S. National Library of Medicine</span>
    <span class="trust">🔍 Every fact cited</span>
    <span class="trust">💬 Plain language</span>
  </div>
  <div class="hero-art">{HEART_ART}</div>
  {ECG_LINE}
</div>
""",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

pending: str | None = None
if not st.session_state.messages:
    st.markdown(
        '<div class="section-label">Questions people often ask</div>', unsafe_allow_html=True
    )
    cols = st.columns(2)
    for i, (icon, example) in enumerate(EXAMPLES):
        if cols[i % 2].button(f"{icon}  {example}", key=f"ex{i}", width="stretch"):
            pending = example

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(
        msg["role"], avatar=USER_AVATAR if msg["role"] == "user" else GUIDE_AVATAR
    ):
        if msg["role"] == "user":
            st.markdown(html.escape(msg["content"]))
        else:
            render_assistant(msg, i, latest=i == len(st.session_state.messages) - 1)

prompt = (
    st.chat_input("Describe what you'd like to know, e.g. “Why do I get heartburn at night?”")
    or pending
)
if prompt and len(prompt.strip()) >= 3:
    st.session_state.messages.append({"role": "user", "content": prompt.strip()})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(html.escape(prompt.strip()))
    with st.chat_message("assistant", avatar=GUIDE_AVATAR):
        try:
            with st.spinner("Looking through MedlinePlus for you…"):
                data = ask_api(prompt.strip(), top_k)
        except httpx.HTTPStatusError as exc:
            st.error(f"API error {exc.response.status_code}: {exc.response.text[:300]}")
            st.stop()
        except httpx.HTTPError as exc:
            st.error(f"Could not reach the API at {API_URL}: {exc}")
            st.stop()
        msg = {"role": "assistant", "data": data}
        st.session_state.messages.append(msg)
        render_assistant(msg, len(st.session_state.messages) - 1, latest=True)
        if pending:
            st.rerun()  # hide the example buttons after the first question
elif prompt:
    st.toast("Please type a slightly longer question.")

st.markdown(
    '<div class="meta" style="text-align:center;margin-top:2rem">Health information from '
    '<a href="https://medlineplus.gov" target="_blank">MedlinePlus.gov</a>, '
    "U.S. National Library of Medicine</div>",
    unsafe_allow_html=True,
)
