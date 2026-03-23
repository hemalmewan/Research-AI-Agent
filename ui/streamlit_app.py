"""
streamlit_app.py
================
Main Streamlit UI for the Research AI Agent system.

Run with:
    streamlit run ui/streamlit_app.py

    (Execute from the project root directory.)
"""

import streamlit as st
import requests
import plotly.graph_objects as go
from pathlib import Path
import base64

API_BASE = "http://localhost:8000"
AGENT_IMAGE_PATH = Path(__file__).resolve().parent / "assets" / "research-gpt.png"

st.set_page_config(
    page_title="Research AI Agent",
    page_icon="🧠",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Global CSS — dark navy theme + horizontal navbar styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* ── Base dark theme ── */
    html, body, .stApp {
        background-color: #0b1120 !important;
        color: #e5e7eb !important;
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
    }
    [data-testid="stHeader"] {
        background-color: #0b1120 !important;
        border-bottom: none !important;
        height: 0 !important;
        min-height: 0 !important;
        display: none !important;
    }
    [data-testid="stSidebar"] { display: none !important; }
    .block-container {
        padding-top: 1.1rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1200px;
    }

    /* ── Horizontal navbar container ── */
    .navbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.85rem 0;
        background-color: #0b1120;
        border-bottom: 1px solid #1e293b;
        margin-bottom: 0.15rem;
    }
    .navbar-brand {
        font-size: 1.2rem;
        font-weight: 800;
        color: #ffffff;
        display: flex;
        align-items: center;
        gap: 0.45rem;
        letter-spacing: -0.01em;
        white-space: nowrap;
    }
    .brand-row {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        min-height: 52px;
        margin-bottom: 0.2rem;
        overflow: visible;
    }
    .brand-logo {
        width: 44px;
        height: 44px;
        object-fit: contain;
        display: block;
        flex-shrink: 0;
    }
    .brand-title {
        font-size: 1.7rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.2;
        letter-spacing: -0.01em;
        white-space: nowrap;
    }
    .navbar-links {
        display: flex;
        gap: 2.2rem;
        align-items: center;
    }
    .navbar-links a {
        color: #9ca3af;
        text-decoration: none;
        font-size: 0.98rem;
        font-weight: 500;
        transition: color 0.15s;
    }
    .navbar-links a:hover { color: #004C99; }
    .navbar-links a.active { color: #ffffff; font-weight: 600; }

    /* ── Streamlit nav buttons styled as links ── */
    div[data-testid="stHorizontalBlock"] > div > div > div > button {
        background: #0b1120 !important;
        border: none !important;
        color: #ffffff !important;
        font-size: 0.98rem !important;
        font-weight: 500 !important;
        padding: 0.3rem 0.1rem !important;
        box-shadow: none !important;
        border-radius: 0 !important;
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
    }
    div[data-testid="stHorizontalBlock"] > div > div > div > button:hover {
        color: #004C99 !important;
        background: #0b1120 !important;
        text-decoration: underline !important;
    }
    div[data-testid="stHorizontalBlock"] > div > div > div > button:focus,
    div[data-testid="stHorizontalBlock"] > div > div > div > button:active {
        color: #ffffff !important;
        background: #0b1120 !important;
        box-shadow: none !important;
        outline: none !important;
    }

    /* Remove default white fill from non-primary Streamlit buttons (navbar links) */
    div[data-testid="stButton"] > button[kind="secondary"] {
        background: #0b1120 !important;
        color: #ffffff !important;
        border: none !important;
        font-size: 0.98rem !important;
        font-weight: 500 !important;
    }
    div[data-testid="stButton"] > button[kind="secondary"]:hover,
    div[data-testid="stButton"] > button[kind="secondary"]:hover p,
    div[data-testid="stButton"] > button[kind="secondary"]:hover span {
        color: #004C99 !important;
        background: #0b1120 !important;
    }
    div[data-testid="stButton"] > button[kind="secondary"] p,
    div[data-testid="stButton"] > button[kind="secondary"] span {
        font-size: 0.98rem !important;
    }

    /* ── Home feature visuals ── */
    .feature-icon {
        width: 40px;
        height: 40px;
        border-radius: 10px;
        background: #111827;
        border: 1px solid #1e293b;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        margin-bottom: 0.55rem;
    }

    /* ── Hero section ── */
    .hero-title {
        font-size: 3.4rem;
        font-weight: 800;
        text-align: center;
        margin-top: 3rem;
        margin-bottom: 0.4rem;
        color: #ffffff;
        line-height: 1.15;
        letter-spacing: -0.02em;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    .hero-highlight {
        background: linear-gradient(90deg, #f472b6 0%, #a78bfa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .hero-sub {
        font-size: 1.05rem;
        text-align: center;
        color: #9ca3af;
        max-width: 580px;
        margin: 0 auto 2rem auto;
        line-height: 1.75;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }

    /* ── Pill tags ── */
    .tag {
        display: inline-block;
        background: #1e293b;
        color: #7dd3fc;
        border: 1px solid #334155;
        border-radius: 999px;
        padding: 0.25rem 0.85rem;
        margin: 0.25rem;
        font-size: 0.82rem;
        font-family: 'Inter', monospace;
    }
    .tags-center { text-align: center; margin-bottom: 2rem; }

    /* ── Feature cards ── */
    .feature-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.4rem;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    .feature-text {
        font-size: 0.9rem;
        color: #9ca3af;
        line-height: 1.65;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }

    /* ── Section titles ── */
    h1, h2, h3 {
        color: #ffffff !important;
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
        letter-spacing: -0.01em;
    }

    /* ── Inputs & buttons ── */
    [data-testid="stTextInput"] input {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        color: #e5e7eb !important;
        border-radius: 8px !important;
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
        font-size: 0.95rem !important;
    }
    [data-testid="stTextInput"] input::placeholder { color: #6b7280 !important; }
    button[kind="primary"] {
        background: linear-gradient(90deg, #7c3aed, #2563eb) !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
    }

    /* ── Expanders ── */
    [data-testid="stExpander"] {
        background-color: #111827 !important;
        border: 1px solid #1e293b !important;
        border-radius: 8px !important;
    }
    [data-testid="stExpander"] summary {
        color: #e5e7eb !important;
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
        font-size: 0.95rem !important;
    }

    /* ── Metrics ── */
    [data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 0.8rem 1rem;
    }
    [data-testid="stMetricLabel"] { color: #9ca3af !important; font-size: 0.82rem !important; }
    [data-testid="stMetricValue"] { color: #ffffff !important; font-size: 1.5rem !important; font-weight: 700 !important; }

    /* ── Divider ── */
    hr { border-color: #1e293b !important; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0b1120; }
    ::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Horizontal navbar (visual brand + links, driven by session state buttons)
# ---------------------------------------------------------------------------
NAV_PAGES = ["Home", "Research Assistant", "Metrics", "FAQ", "Help"]

if "page" not in st.session_state:
    st.session_state.page = "Home"

# Brand row
if AGENT_IMAGE_PATH.exists():
    logo_b64 = base64.b64encode(AGENT_IMAGE_PATH.read_bytes()).decode("utf-8")
    brand_html = f"""
    <div class="brand-row">
        <img class="brand-logo" src="data:image/png;base64,{logo_b64}" alt="Research GPT Logo" />
        <div class="brand-title">Research GPT</div>
    </div>
    """
else:
    brand_html = """
    <div class="brand-row">
        <div class="brand-title">Research GPT</div>
    </div>
    """
st.markdown(brand_html, unsafe_allow_html=True)

# Nav buttons in a centered row
nav_cols = st.columns([2, 1, 1.6, 1, 0.8, 0.8, 2])
labels = ["Home", "Research Assistant", "Metrics", "FAQ", "Help"]
for i, label in enumerate(labels):
    with nav_cols[i + 1]:
        if st.button(label, key=f"nav_{label}", use_container_width=True):
            st.session_state.page = label
            st.rerun()

st.markdown("<hr style='margin-top:0;'>", unsafe_allow_html=True)

page = st.session_state.page

# ---------------------------------------------------------------------------
# Shared session state for the last research result
# ---------------------------------------------------------------------------
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_query" not in st.session_state:
    st.session_state.last_query = ""

# ===========================================================================
# HOME PAGE
# ===========================================================================
if page == "Home":
    st.markdown(
        '<div class="hero-title">Say Goodbye to <span class="hero-highlight">Hours of Research</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-sub">'
        "Your AI-powered research assistant that combines retrieval, reasoning, and "
        "reflection to deliver accurate, structured, and actionable insights in seconds."
        "</div>",
        unsafe_allow_html=True,
    )

    tags = ["AI", "Prompt Engineering", "LLM Engineering", "OpenAI", "Agentic AI"]
    tag_html = "".join(f'<span class="tag">{t}</span>' for t in tags)
    st.markdown(f'<div class="tags-center">{tag_html}</div>', unsafe_allow_html=True)

    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="feature-icon">🧠</div>', unsafe_allow_html=True)
        st.markdown('<div class="feature-title">ReAct Agent</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="feature-text">Iteratively reasons, retrieves from internal knowledge and the web, '
            'then synthesises a grounded answer.</div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown('<div class="feature-icon">🔁</div>', unsafe_allow_html=True)
        st.markdown('<div class="feature-title">Reflection Agent</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="feature-text">Critiques the initial answer and revises it, producing a higher-quality, '
            'more comprehensive response.</div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown('<div class="feature-icon">📊</div>', unsafe_allow_html=True)
        st.markdown('<div class="feature-title">LLM Evaluation</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="feature-text">Scores both answers across Completeness, Accuracy, Clarity, Actionability, '
            'and Safety — quantifying the improvement.</div>',
            unsafe_allow_html=True,
        )

# ===========================================================================
# RESEARCH ASSISTANT PAGE
# ===========================================================================
elif page == "Research Assistant":
    st.title("Research Assistant")
    st.write("Ask any research question and see the self-improving AI pipeline in action.")

    query = st.text_input(
        "Enter your research question",
        placeholder="e.g. What is edge computing and how does it differ from cloud computing?",
    )

    if st.button("Generate Answer", type="primary"):
        if not query.strip():
            st.warning("Please enter a research question.")
        else:
            with st.spinner("Running ReAct + Reflection pipeline... This may take a minute."):
                try:
                    response = requests.post(
                        f"{API_BASE}/research",
                        json={"query": query},
                        timeout=300,
                    )
                    response.raise_for_status()
                    data = response.json()
                    st.session_state.last_result = data
                    st.session_state.last_query = query
                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to the backend. Make sure the FastAPI server is running on port 8000.")
                    st.code("uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload")
                    st.stop()
                except Exception as e:
                    st.error(f"Error: {e}")
                    st.stop()

    data = st.session_state.last_result

    if data:
        st.divider()

        # Answers side-by-side
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Initial Answer")
            st.markdown(data.get("react_answer", ""))
        with col2:
            st.subheader("Improved Answer")
            st.markdown(data.get("reflection_answer", ""))

        st.divider()

        # Quick metrics row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Latency", f"{data.get('latency_ms', 0):,} ms")
        m2.metric("Total Cost", f"${data.get('cost', 0):.5f}")

        metrics = data.get("metrics", {})
        react_overall = metrics.get("react_score", {}).get("overall", 0)
        reflect_overall = metrics.get("reflection_score", {}).get("overall", 0)
        m3.metric("ReAct Score", f"{react_overall:.1f} / 10")
        m4.metric("Reflection Score", f"{reflect_overall:.1f} / 10", delta=f"+{reflect_overall - react_overall:.1f}")

        # Score bar chart
        if metrics.get("react_score") and metrics.get("reflection_score"):
            st.subheader("Score Comparison")
            dims = [k for k in metrics["react_score"] if k != "overall"]
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name="ReAct",
                x=dims,
                y=[metrics["react_score"][k] for k in dims],
                marker_color="#60a5fa",
            ))
            fig.add_trace(go.Bar(
                name="Reflection",
                x=dims,
                y=[metrics["reflection_score"][k] for k in dims],
                marker_color="#34d399",
            ))
            fig.update_layout(
                barmode="group",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e5e7eb",
                margin=dict(t=20, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

        # Sources
        sources = data.get("sources", [])
        if sources:
            with st.expander(f"Sources ({len(sources)})"):
                for s in sources:
                    st.markdown(f"- {s}")

        # ReAct reasoning steps
        steps = data.get("steps", [])
        if steps:
            with st.expander(f"ReAct Reasoning Steps ({len(steps)})"):
                for step in steps:
                    st.markdown(
                        f"**Iteration {step['iteration']}** — `{step['action']}`  \n"
                        f"{step.get('thought', '')}"
                    )

# ===========================================================================
# METRICS PAGE
# ===========================================================================
elif page == "Metrics":
    st.title("Dashboard")

    try:
        response = requests.get(f"{API_BASE}/metrics", timeout=10)
        response.raise_for_status()
        metrics_data = response.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the backend API on port 8000.")
        st.stop()
    except Exception as e:
        st.error(f"Error fetching metrics: {e}")
        st.stop()

    agg = metrics_data.get("aggregate", {})
    history = metrics_data.get("history", [])

    # Aggregate cards
    st.subheader("Aggregate Stats")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Runs", agg.get("total_runs", 0))
    c2.metric("Avg Latency", f"{agg.get('avg_latency_ms', 0):,} ms")
    c3.metric("Total Cost", f"${agg.get('total_cost', 0):.5f}")
    c4.metric("Avg ReAct Score", f"{agg.get('avg_react_overall', 0):.1f}")
    c5.metric("Avg Reflection Score", f"{agg.get('avg_reflection_overall', 0):.1f}")

    if not history:
        st.info("No research runs yet. Use the Research Assistant page to run queries.")
        st.stop()

    st.divider()

    # Per-run chart (last run or latest selected)
    st.subheader("Score Comparison — Latest Run")
    latest = history[-1]
    latest_metrics = latest.get("metrics", {})

    if latest_metrics.get("react_score") and latest_metrics.get("reflection_score"):
        dims = [k for k in latest_metrics["react_score"] if k != "overall"]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="ReAct",
            x=dims,
            y=[latest_metrics["react_score"][k] for k in dims],
            marker_color="#60a5fa",
        ))
        fig.add_trace(go.Bar(
            name="Reflection",
            x=dims,
            y=[latest_metrics["reflection_score"][k] for k in dims],
            marker_color="#34d399",
        ))
        fig.update_layout(
            barmode="group",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e5e7eb",
            margin=dict(t=10, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        col1.metric("Latency", f"{latest.get('latency_ms', 0):,} ms")
        col2.metric("Cost", f"${latest.get('cost', 0):.5f}")

    # Run history table
    st.subheader("Run History")
    for i, run in enumerate(reversed(history), 1):
        with st.expander(f"Run {len(history) - i + 1}: {run.get('query', '')[:80]}"):
            col1, col2 = st.columns(2)
            col1.markdown(f"**Latency:** {run.get('latency_ms', 0):,} ms")
            col2.markdown(f"**Cost:** ${run.get('cost', 0):.5f}")

            run_m = run.get("metrics", {})
            if run_m.get("react_score"):
                st.markdown(
                    f"ReAct overall: **{run_m['react_score'].get('overall', 0):.1f}**  |  "
                    f"Reflection overall: **{run_m['reflection_score'].get('overall', 0):.1f}**  |  "
                    f"Improvement: **+{run_m['improvement'].get('overall', 0):.1f}**"
                )

# ===========================================================================
# FAQ PAGE
# ===========================================================================
elif page == "FAQ":
    st.title("Frequently Asked Questions")

    with st.expander("What is this system?"):
        st.write(
            "This is a Research AI Agent that uses a ReAct (Reasoning + Acting) agent "
            "combined with a Reflection agent to produce accurate, well-researched answers. "
            "It retrieves information from an internal knowledge base (PDF documents) and "
            "performs live web searches to ground its responses."
        )

    with st.expander("What is a ReAct agent?"):
        st.write(
            "ReAct (Reasoning + Acting) is an agent design pattern where the AI iteratively "
            "thinks about the problem, chooses an action (retrieve from knowledge base or search "
            "the web), observes the result, and repeats — until it has enough information to "
            "produce a final answer. This grounds responses in real retrieved evidence."
        )

    with st.expander("What is the Reflection agent?"):
        st.write(
            "The Reflection agent takes the initial ReAct answer and improves it through a "
            "Critique → Revise cycle. It identifies weaknesses (missing details, inaccuracies, "
            "unclear reasoning) and produces a refined version that addresses those issues. "
            "This self-improvement loop is what makes the system produce noticeably better answers."
        )

    with st.expander("How are answers evaluated?"):
        st.write(
            "An LLM-based evaluator scores each answer across five dimensions: "
            "Completeness, Accuracy, Clarity, Actionability, and Safety — each on a 1–10 scale. "
            "The improvement column shows the per-dimension gain of the Reflection answer "
            "over the ReAct answer."
        )

    with st.expander("What documents are in the knowledge base?"):
        st.write(
            "The internal knowledge base contains research papers on: "
            "Active Learning (Shannon entropy, uncertainty sampling), "
            "Multimodal AI (MTCNN, MobileNet, depth-wise convolution, speech spectrograms, edge computing), "
            "and Neural Network Pruning & Quantization. "
            "Queries on these topics will benefit from RAG retrieval."
        )

    with st.expander("How long does a research query take?"):
        st.write(
            "Typically 30–90 seconds, depending on the complexity of the query, "
            "the number of ReAct iterations, and LLM API latency. "
            "The spinner on the Research Assistant page indicates when the pipeline is running."
        )

    with st.expander("How much does each query cost?"):
        st.write(
            "Cost depends on the LLM provider and model. With OpenRouter + gpt-4o-mini, "
            "a typical query costs $0.002–$0.05 in total across all pipeline steps "
            "(ReAct thinking, answering, Reflection, and Evaluation)."
        )

# ===========================================================================
# HELP PAGE
# ===========================================================================
elif page == "Help":
    st.title("Help & Setup Guide")

    st.subheader("How to Use the System")
    st.markdown(
        """
        1. Make sure the FastAPI backend is running:
           ```
           uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
           ```
        2. In a separate terminal, launch this Streamlit UI:
           ```
           streamlit run ui/streamlit_app.py
           ```
        3. Navigate to **Research Assistant** in the navbar.
        4. Enter your question and click **Run Research**.
        5. Review the Initial Answer (ReAct) and Improved Answer (Reflection) side by side.
        6. Check the **Metrics** page to compare scores across runs.
        """
    )

    st.divider()

    st.subheader("Example Queries")
    examples = [
        "What is edge computing and how does it differ from cloud computing?",
        "Explain the MTCNN architecture and its components.",
        "What are log mel spectrograms and the mathematical formulas they use?",
        "How does active learning reduce annotation cost in machine learning?",
        "What is network pruning and why is it important for model deployment?",
        "Explain depth-wise separable convolutions and their efficiency gains.",
    ]
    for ex in examples:
        st.markdown(f"- *{ex}*")

    st.divider()

    st.subheader("Environment Setup")
    st.markdown(
        """
        Ensure your `.env` file contains the following keys:

        ```
        OPENROUTER_API_KEY=...   # or OPENAI_API_KEY
        TAVILY_API_KEY=...
        QDRANT_API_KEY=...
        QDRANT_URL=...
        ```
        """
    )

    st.divider()

    st.subheader("Troubleshooting")
    with st.expander("Backend connection error"):
        st.write(
            "Ensure uvicorn is running from the project root directory "
            "(`uvicorn app.main:app --reload`). Check that port 8000 is not in use."
        )
    with st.expander("Slow first response"):
        st.write(
            "The first query after server startup may be slow because the system initialises "
            "the Qdrant connection, checks the index, and loads all singletons. "
            "Subsequent queries will be faster."
        )
    with st.expander("API key errors"):
        st.write(
            "Double-check all keys in your `.env` file. The config validates them at startup — "
            "any missing key will cause a ValueError with the name of the missing variable."
        )
    with st.expander("No results from knowledge base"):
        st.write(
            "If the Qdrant collection is empty, the system will trigger re-indexing on startup. "
            "This can take 2–5 minutes for 567 chunks. Check the FastAPI terminal output for "
            "indexing progress."
        )
