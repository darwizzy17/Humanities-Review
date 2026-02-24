import os
import io
import json
import time
from typing import Dict, List, Tuple, Optional

import streamlit as st
from pypdf import PdfReader

# OpenAI SDK (Responses API)
from openai import OpenAI


# ----------------------------
# App Config
# ----------------------------
st.set_page_config(
    page_title="Study Materials + AP-Style MCQ Generator",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Study Materials Builder + AP-Style MCQ Generator")
st.caption("Upload a file → generate study materials + AP-style multiple-choice questions.")


# ----------------------------
# Helpers: File Parsing
# ----------------------------
def read_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    chunks = []
    for page in reader.pages:
        text = page.extract_text() or ""
        # light cleanup
        text = text.replace("\x00", " ").strip()
        if text:
            chunks.append(text)
    return "\n\n".join(chunks).strip()


def read_text(file_bytes: bytes) -> str:
    # best-effort decode
    for enc in ["utf-8", "utf-16", "latin-1"]:
        try:
            return file_bytes.decode(enc)
        except Exception:
            continue
    return file_bytes.decode("utf-8", errors="ignore")


def extract_text_from_upload(uploaded_file) -> Tuple[str, str]:
    """
    Returns: (doc_text, doc_label)
    """
    file_bytes = uploaded_file.read()
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        return read_pdf(file_bytes), uploaded_file.name
    elif name.endswith(".txt") or name.endswith(".md"):
        return read_text(file_bytes), uploaded_file.name
    else:
        # try text decode fallback
        return read_text(file_bytes), uploaded_file.name


# ----------------------------
# Helpers: Chunking / Context control
# ----------------------------
def chunk_text(text: str, max_chars: int = 12000) -> List[str]:
    """
    Simple char-based chunking to avoid very long prompts.
    """
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        # try to break on a paragraph boundary
        window = text[start:end]
        cut = window.rfind("\n\n")
        if cut > 2000:  # only if we found a decent paragraph break
            end = start + cut
            window = text[start:end]
        chunks.append(window.strip())
        start = end
    return [c for c in chunks if c]


def join_summaries(summaries: List[str]) -> str:
    return "\n\n".join([s.strip() for s in summaries if s.strip()])


# ----------------------------
# OpenAI Client
# ----------------------------
def get_openai_client() -> Optional[OpenAI]:
    # Prefer Streamlit secrets, then env var
    api_key = None
    if "OPENAI_API_KEY" in st.secrets:
        api_key = st.secrets["OPENAI_API_KEY"]
    else:
        api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        return None

    return OpenAI(api_key=api_key)


def responses_text(client: OpenAI, model: str, instructions: str, user_input: str, temperature: float = 0.4) -> str:
    """
    Calls Responses API and returns plain text output.
    """
    resp = client.responses.create(
        model=model,
        instructions=instructions,
        input=user_input,
        temperature=temperature,
    )
    # SDK returns aggregated output text helper:
    return (resp.output_text or "").strip()


# ----------------------------
# Prompt Builders
# ----------------------------
BASE_INSTRUCTIONS = """You are an expert AP Humanities teacher and exam writer.
You create accurate, high-quality study materials from the provided source text.
Rules:
- Use only information that is supported by the source text.
- If the source text is missing a detail, say "Not specified in the source."
- Keep writing student-friendly and structured.
- Avoid hallucinating names/dates/events not present in the source.
"""

def prompt_study_guide(source_text: str, level: str, focus: str) -> str:
    return f"""
SOURCE TEXT (authoritative):
\"\"\"{source_text}\"\"\"

TASK:
Create a {level} study guide.

FOCUS:
{focus}

FORMAT:
1) Big-picture overview (5-8 bullets)
2) Key terms (10-25 items): term — definition (1 line each)
3) Timeline (8-15 entries): date/year — event — significance (1 line)
4) Cause/Effect map (bullets)
5) 10 quick-check questions (short answer) with answers
"""


def prompt_flashcards(source_text: str, n: int, focus: str) -> str:
    return f"""
SOURCE TEXT:
\"\"\"{source_text}\"\"\"

TASK:
Create {n} flashcards.

FOCUS:
{focus}

FORMAT:
Return JSON with:
{{
  "flashcards": [
    {{"front": "...", "back": "..."}},
    ...
  ]
}}
Constraints:
- Front should be short.
- Back should be 1–3 sentences.
"""


def prompt_timeline(source_text: str, n: int, focus: str) -> str:
    return f"""
SOURCE TEXT:
\"\"\"{source_text}\"\"\"

TASK:
Create a timeline of {n} entries.

FOCUS:
{focus}

FORMAT:
Return JSON with:
{{
  "timeline": [
    {{"date": "YYYY or Month YYYY", "event": "...", "why_it_matters": "..."}},
    ...
  ]
}}
If exact dates are not in the source, use approximate years and label as approximate.
"""


def prompt_mcq(source_text: str, n: int, difficulty: str, focus: str) -> str:
    return f"""
SOURCE TEXT:
\"\"\"{source_text}\"\"\"

TASK:
Write {n} AP-style multiple choice questions (MCQs) at difficulty: {difficulty}.

FOCUS:
{focus}

QUESTION REQUIREMENTS:
- 4 options (A-D)
- One correct answer
- Provide a 2–4 sentence explanation referencing the source
- Mix skills: factual recall, cause/effect, comparison, interpretation of claims, chronology
- Avoid trick questions that rely on outside facts not in the source.

FORMAT:
Return JSON with:
{{
  "mcq": [
    {{
      "question": "...",
      "choices": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
      "answer": "A|B|C|D",
      "explanation": "..."
    }},
    ...
  ]
}}
"""


# ----------------------------
# UI State
# ----------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    model = st.selectbox(
        "OpenAI model",
        options=["gpt-5.2", "gpt-5.1", "gpt-4.1", "gpt-4o", "gpt-4.1-mini"],
        index=0,
        help="Pick a model available in your OpenAI account.",
    )
    temperature = st.slider("Creativity (temperature)", 0.0, 1.0, 0.4, 0.05)
    st.divider()
    st.subheader("🔑 API Key")
    st.write("Set `OPENAI_API_KEY` in Streamlit Secrets or environment variables.")
    st.caption("Streamlit Cloud: App → Settings → Secrets → add OPENAI_API_KEY.")


client = get_openai_client()
if client is None:
    st.warning("No OpenAI API key found. Add `OPENAI_API_KEY` to Streamlit secrets or your environment to enable AI features.")
    st.stop()


# ----------------------------
# Main: Upload
# ----------------------------
uploaded = st.file_uploader("Upload a source file (PDF, TXT, MD)", type=["pdf", "txt", "md"])
focus = st.text_input("Topic focus (optional)", value="Key themes, causes/effects, important people/events, and vocabulary")

if uploaded:
    doc_text, doc_label = extract_text_from_upload(uploaded)
    doc_text = doc_text.strip()

    if not doc_text:
        st.error("Couldn't extract any text from that file. Try a different file (or a text-based PDF).")
        st.stop()

    st.success(f"Loaded: {doc_label}  •  {len(doc_text):,} characters extracted")

    # Build a short "working summary" if doc is huge
    chunks = chunk_text(doc_text, max_chars=12000)

    with st.expander("Preview extracted text"):
        st.write(doc_text[:4000] + ("\n\n... (truncated preview)" if len(doc_text) > 4000 else ""))

    # Pre-summarize if many chunks
    if len(chunks) > 1:
        st.info(f"Large document detected ({len(chunks)} chunks). Creating a compact summary first for better results...")
        summaries = []
        prog = st.progress(0)
        for i, ch in enumerate(chunks):
            user_in = f"""
SOURCE TEXT CHUNK {i+1}/{len(chunks)}:
\"\"\"{ch}\"\"\"

TASK:
Write a compact summary (200-350 words) capturing:
- main topics
- important names/terms
- key chronology (years)
- major cause/effect relationships
"""
            s = responses_text(
                client=client,
                model=model,
                instructions=BASE_INSTRUCTIONS,
                user_input=user_in,
                temperature=min(0.5, temperature),
            )
            summaries.append(s)
            prog.progress((i + 1) / len(chunks))
            time.sleep(0.05)

        working_text = join_summaries(summaries)
        with st.expander("View AI-created working summary (used for generation)"):
            st.write(working_text)
    else:
        working_text = doc_text

    st.divider()

    # ----------------------------
    # Tabs: Study Materials
    # ----------------------------
    tab1, tab2, tab3, tab4 = st.tabs(["🧾 Study Guide", "🧠 Flashcards", "🗓️ Timeline", "✅ AP-Style MCQs"])

    with tab1:
        colA, colB = st.columns([1, 1])
        with colA:
            guide_level = st.selectbox("Study guide length", ["super concise", "concise", "detailed"], index=1)
        with colB:
            guide_focus = st.text_input("Guide focus", value=focus)

        if st.button("Generate Study Guide", type="primary"):
            with st.spinner("Generating study guide..."):
                out = responses_text(
                    client=client,
                    model=model,
                    instructions=BASE_INSTRUCTIONS,
                    user_input=prompt_study_guide(working_text, guide_level, guide_focus),
                    temperature=temperature,
                )

            st.subheader("Study Guide")
            st.write(out)
            st.download_button(
                "Download Study Guide (.txt)",
                data=out.encode("utf-8"),
                file_name="study_guide.txt",
                mime="text/plain",
            )

    with tab2:
        colA, colB = st.columns([1, 1])
        with colA:
            n_cards = st.slider("Number of flashcards", 10, 80, 30, 5)
        with colB:
            cards_focus = st.text_input("Flashcard focus", value=focus, key="cards_focus")

        if st.button("Generate Flashcards", type="primary"):
            with st.spinner("Generating flashcards..."):
                raw = responses_text(
                    client=client,
                    model=model,
                    instructions=BASE_INSTRUCTIONS,
                    user_input=prompt_flashcards(working_text, n_cards, cards_focus),
                    temperature=temperature,
                )

            try:
                data = json.loads(raw)
                cards = data.get("flashcards", [])
            except Exception:
                st.error("The model output wasn't valid JSON. Try again (or lower temperature).")
                st.code(raw)
                st.stop()

            st.subheader("Flashcards")
            for i, fc in enumerate(cards, start=1):
                with st.expander(f"{i}. {fc.get('front','(no front)')}"):
                    st.write(fc.get("back", ""))

            st.download_button(
                "Download Flashcards (JSON)",
                data=json.dumps(data, indent=2).encode("utf-8"),
                file_name="flashcards.json",
                mime="application/json",
            )

    with tab3:
        colA, colB = st.columns([1, 1])
        with colA:
            n_tl = st.slider("Timeline entries", 6, 30, 12, 1)
        with colB:
            tl_focus = st.text_input("Timeline focus", value=focus, key="tl_focus")

        if st.button("Generate Timeline", type="primary"):
            with st.spinner("Generating timeline..."):
                raw = responses_text(
                    client=client,
                    model=model,
                    instructions=BASE_INSTRUCTIONS,
                    user_input=prompt_timeline(working_text, n_tl, tl_focus),
                    temperature=temperature,
                )

            try:
                data = json.loads(raw)
                items = data.get("timeline", [])
            except Exception:
                st.error("The model output wasn't valid JSON. Try again (or lower temperature).")
                st.code(raw)
                st.stop()

            st.subheader("Timeline")
            for it in items:
                st.markdown(f"**{it.get('date','(date)')}** — {it.get('event','')}  \n*Why it matters:* {it.get('why_it_matters','')}")

            st.download_button(
                "Download Timeline (JSON)",
                data=json.dumps(data, indent=2).encode("utf-8"),
                file_name="timeline.json",
                mime="application/json",
            )

    with tab4:
        colA, colB, colC = st.columns([1, 1, 1])
        with colA:
            n_q = st.slider("Number of MCQs", 5, 30, 10, 1)
        with colB:
            difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
        with colC:
            mcq_focus = st.text_input("MCQ focus", value=focus, key="mcq_focus")

        st.caption("These MCQs are generated to be AP-style: 4 options, one correct, explanation included.")

        if st.button("Generate AP-Style MCQs", type="primary"):
            with st.spinner("Generating MCQs..."):
                raw = responses_text(
                    client=client,
                    model=model,
                    instructions=BASE_INSTRUCTIONS,
                    user_input=prompt_mcq(working_text, n_q, difficulty, mcq_focus),
                    temperature=temperature,
                )

            try:
                data = json.loads(raw)
                qs = data.get("mcq", [])
            except Exception:
                st.error("The model output wasn't valid JSON. Try again (or lower temperature).")
                st.code(raw)
                st.stop()

            st.subheader("AP-Style MCQs")
            for idx, q in enumerate(qs, start=1):
                st.markdown(f"### Q{idx}. {q.get('question','')}")
                choices = q.get("choices", {})
                for letter in ["A", "B", "C", "D"]:
                    if letter in choices:
                        st.markdown(f"- **{letter}.** {choices[letter]}")
                st.markdown(f"**Answer:** {q.get('answer','')}")
                st.markdown(f"**Explanation:** {q.get('explanation','')}")
                st.divider()

            st.download_button(
                "Download MCQs (JSON)",
                data=json.dumps(data, indent=2).encode("utf-8"),
                file_name="ap_style_mcqs.json",
                mime="application/json",
            )
else:
    st.info("Upload a file to begin. Then use the tabs to generate study materials and AP-style MCQs.")
