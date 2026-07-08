"""EvidenceBot — Streamlit UI for citation-verified student finance Q&A."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from src.config import OLLAMA_MODEL
from src.generate import check_ollama_available
from src.pipeline import ask
from src.retrieve import get_retriever

st.set_page_config(
    page_title="EvidenceBot — Student Finance",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def _load_retriever():
    return get_retriever()


st.title("EvidenceBot 🎓")
st.markdown("##### Your AI-powered guide to student aid — every answer backed by verified sources.")

# Check index exists
chunks_path = ROOT / "data" / "processed" / "chunks.json"
if not chunks_path.exists():
    st.error("Index not built yet. Run: `python scripts/setup_pipeline.py`")
    st.stop()

ollama_ok, ollama_msg = check_ollama_available()
if not ollama_ok:
    st.warning(f"LLM not ready: {ollama_msg}")

EXAMPLE_QUESTIONS = [
    "What is the difference between subsidized and unsubsidized loans?",
    "How does Public Service Loan Forgiveness work?",
    "What are signs of a student loan scam?",
    "When should I file the FAFSA?",
    "What is the grace period on federal loans?",
]

with st.sidebar:
    st.header("About")
    st.markdown(
        """
        EvidenceBot retrieves facts from public student finance guides,
        generates answers with **inline citations**, and verifies each
        claim against the source text.

        **Stack:** Ollama + ChromaDB + sentence-transformers

        **Model:** `{model}`

        > Not financial advice. For official guidance visit [studentaid.gov](https://studentaid.gov).
        """.format(model=OLLAMA_MODEL)
    )
    st.divider()
    st.subheader("Try an example")
    for q in EXAMPLE_QUESTIONS:
        if st.button(q, key=q, use_container_width=True):
            st.session_state["question"] = q

question = st.text_input(
    "Ask a student finance question",
    value=st.session_state.get("question", ""),
    placeholder="e.g. Do Pell Grants need to be repaid?",
)

col1, col2 = st.columns([1, 4])
with col1:
    ask_btn = st.button("Ask EvidenceBot", type="primary", disabled=not ollama_ok)
with col2:
    if not ollama_ok:
        st.caption("Start Ollama and pull the model to enable Q&A.")

if ask_btn and question.strip():
    with st.spinner("Retrieving sources and generating answer..."):
        try:
            result = ask(question.strip())
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()

    st.divider()

    # Confidence badge
    score = result.verification.faithfulness_score
    if result.refused:
        st.warning("Insufficient evidence — the system refused to answer.")
    elif result.verification.passed:
        st.success(f"Verified answer — faithfulness {score:.0%}")
    else:
        st.warning(f"Low confidence — faithfulness {score:.0%}. Verify sources below.")

    st.markdown("### Answer")
    st.write(result.answer)

    if result.citations:
        st.markdown("### Citations")
        st.write(", ".join(f"`{c}`" for c in result.citations))

    st.markdown("### Retrieved sources")
    for i, chunk in enumerate(result.chunks, 1):
        with st.expander(f"Source {i}: {chunk.title} (score: {chunk.score:.2f})"):
            st.caption(f"ID: `{chunk.chunk_id}` · {chunk.source_url}")
            st.markdown(chunk.text)

    if result.verification.unsupported_claims:
        st.markdown("### Unsupported claims")
        for claim in result.verification.unsupported_claims:
            st.markdown(f"- {claim}")

elif ask_btn:
    st.info("Please enter a question.")

_load_retriever()
