"""Streamlit dashboard for the Portfolio Analytics Agent.

Run with:
    python -m streamlit run streamlit_app.py

Using ``python -m`` works even when the ``streamlit`` executable is not on PATH
(the usual case on Windows with a ``pip install --user`` installation).

Running ``python streamlit_app.py`` is also supported: the guard below detects
that the script was started outside Streamlit and relaunches it through
``streamlit run``, instead of silently rendering in "bare mode".
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st

from agent import PortfolioAgent
from database import PortfolioDatabase


def _running_inside_streamlit() -> bool:
    """True only when this script is executed by the Streamlit runtime."""
    try:
        return bool(st.runtime.exists())
    except Exception:  # pragma: no cover - very old Streamlit builds
        return False


if __name__ == "__main__" and not _running_inside_streamlit():
    import subprocess
    import sys

    print("Starting the Streamlit server... (Ctrl+C to stop)")
    raise SystemExit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                os.path.abspath(__file__),
                *sys.argv[1:],
            ]
        )
    )

# ----------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Portfolio Analytics Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }
        .hero {
            background: linear-gradient(135deg, #1d4ed8 0%, #7c3aed 100%);
            color: white;
            padding: 2rem 2.2rem;
            border-radius: 1.2rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 18px 40px rgba(29, 78, 216, 0.18);
        }
        .hero-kicker {
            font-size: 0.72rem;
            letter-spacing: 0.18em;
            font-weight: 700;
            opacity: 0.82;
        }
        .hero h1 {
            margin: 0.35rem 0 0.4rem;
            font-size: 2.1rem;
            line-height: 1.1;
            color: white;
        }
        .hero p {
            margin: 0;
            opacity: 0.9;
            font-size: 1rem;
        }
        .badge {
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            background: rgba(37, 99, 235, 0.12);
            color: #2563eb;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .badge-muted {
            background: rgba(128, 128, 128, 0.14);
            color: inherit;
        }
        .muted {
            color: rgba(128, 128, 128, 0.9);
            font-size: 0.78rem;
            margin-left: 0.4rem;
        }
        .empty-state {
            border: 1px dashed rgba(128, 128, 128, 0.35);
            border-radius: 1rem;
            padding: 1.6rem 1.8rem;
            margin-top: 1rem;
            background: rgba(128, 128, 128, 0.05);
        }
        .empty-state h3 {
            margin: 0 0 0.4rem;
        }
        .empty-state p {
            margin: 0;
            opacity: 0.8;
        }
        div[data-testid="stMetric"] {
            background: rgba(128, 128, 128, 0.06);
            border: 1px solid rgba(128, 128, 128, 0.14);
            padding: 0.8rem 1rem;
            border-radius: 0.9rem;
        }
        div[data-testid="stChatMessage"] {
            border-radius: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

EXAMPLES = [
    "How many portfolios do we have in total?",
    "What are the names of all active portfolios?",
    "What is the total AUM for portfolios with high target risk level?",
    "Show me the top 5 holdings by cost basis in the Growth Equity Fund",
    "What are the sector exposures for the Tech Innovation Fund?",
    "Calculate the sector exposure breakdown for international equity",
    "Find portfolios with holdings in more than 5 different sectors",
    "Which securities are in the Technology sector?",
]

TOOL_LABELS = {
    "sql_query": "SQL query",
    "exposure_calculator": "Exposure calculator",
    "error": "Error",
}
SOURCE_LABELS = {
    "llm": "Gemini",
    "fallback": "Fallback",
    "none": "None",
}


# ----------------------------------------------------------------------
# Cached resources
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_stats() -> dict[str, int]:
    """Small dataset summary shown above the chat."""
    try:
        with PortfolioDatabase() as db:
            stats: dict[str, int] = {}
            for label, table in (
                ("Portfolios", "portfolios"),
                ("Securities", "securities"),
                ("Holdings", "holdings"),
                ("Sectors", "sectors"),
            ):
                _, rows = db.execute(f"SELECT COUNT(*) FROM {table}")
                stats[label] = int(rows[0][0])
            return stats
    except Exception:
        return {}


@st.cache_resource(show_spinner=False)
def get_agent(api_key: str | None, model: str | None, use_llm: bool) -> PortfolioAgent:
    """Keep one agent (and its SQLite connection) alive across reruns."""
    return PortfolioAgent(
        api_key=api_key,
        model=model,
        use_llm=use_llm,
        use_cache=True,
    )


# ----------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------
def pretty_label(value: str) -> str:
    return str(value).replace("_", " ").strip().title()


def format_value(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, float):
        if abs(value - round(value)) < 1e-9:
            return f"{int(round(value)):,}"
        return f"{value:,.2f}"
    return str(value)


def render_response(response: dict[str, Any]) -> None:
    """Render one structured agent response inside a chat message."""
    tool = str(response.get("tool", "unknown"))
    source = str(response.get("source", "unknown"))
    latency = float(response.get("latency_ms") or 0.0)

    tool_label = TOOL_LABELS.get(tool, tool.replace("_", " ").title())
    source_label = SOURCE_LABELS.get(source, source.title())
    st.markdown(
        f'<span class="badge">{tool_label}</span> '
        f'<span class="badge badge-muted">{source_label}</span> '
        f'<span class="muted">{latency:.0f} ms</span>',
        unsafe_allow_html=True,
    )

    if response.get("error"):
        st.error(response["error"])
        return

    if tool == "exposure_calculator":
        st.markdown(response.get("answer", ""))
        exposures = response.get("data", {}).get("exposures") or {}
        if exposures:
            frame = pd.DataFrame(
                [
                    {"Sector": sector, "Exposure (%)": value}
                    for sector, value in exposures.items()
                ]
            )
            chart_col, table_col = st.columns([1.35, 1])
            with chart_col:
                st.bar_chart(
                    frame,
                    x="Sector",
                    y="Exposure (%)",
                    width="stretch",
                )
            with table_col:
                st.dataframe(frame, width="stretch", hide_index=True)
    elif tool == "sql_query":
        rows = response.get("rows") or []
        columns = [str(column) for column in (response.get("columns") or [])]
        if len(rows) == 1 and len(columns) == 1:
            st.metric(
                label=pretty_label(columns[0]),
                value=format_value(rows[0][0]),
            )
        elif rows:
            frame = pd.DataFrame(rows, columns=columns)
            st.dataframe(frame, width="stretch", hide_index=True)
            st.caption(f"{len(rows)} row(s) returned")
        else:
            st.info("No results found.")
    else:
        st.markdown(response.get("answer", ""))

    with st.expander("Details"):
        st.markdown(
            f"**Tool:** `{tool}`  \n"
            f"**Source:** `{source}`  \n"
            f"**Latency:** {latency:.0f} ms"
        )
        if response.get("sql"):
            st.code(response["sql"], language="sql")
        for note in response.get("notes") or []:
            st.caption(f"Note: {note}")
        raw_weights = response.get("data", {}).get("raw_portfolio_weights") or {}
        if raw_weights:
            st.markdown("**Raw portfolio weights** (bonds included in denominator)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Sector": sector, "Weight (%)": value}
                        for sector, value in raw_weights.items()
                    ]
                ),
                width="stretch",
                hide_index=True,
            )


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
default_model = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

with st.sidebar:
    st.markdown("## Settings")
    use_gemini = st.toggle(
        "Use Gemini",
        value=True,
        help="Turn this off to force the deterministic offline planner.",
    )
    api_key_input = st.text_input(
        "Gemini API key",
        type="password",
        placeholder="Uses GEMINI_API_KEY from .env",
        help="Leave blank to use the key from your .env file.",
    )
    model_input = st.text_input(
        "Model",
        value=default_model,
        help="Any Gemini model available to your API key.",
    )
    st.caption(
        "The agent works without a key by using its deterministic fallback planner."
    )

    effective_key = api_key_input.strip() or env_key

    try:
        agent = get_agent(
            effective_key or None,
            model_input.strip() or None,
            use_gemini,
        )
    except Exception as exc:
        st.error(f"Could not initialize the agent: {exc}")
        st.stop()

    if agent.use_llm:
        st.success(f"Gemini ready - {agent.model}")
    else:
        st.info("Offline mode - deterministic fallback")
        if use_gemini and effective_key:
            st.caption(
                "Gemini could not be initialized. Check that `google-genai` is "
                "installed and the key/model are valid."
            )
        elif use_gemini:
            st.caption("No API key found. Add one above or copy `.env.example` to `.env`.")

    stats = load_stats()
    if stats:
        st.markdown("### Dataset")
        st.markdown(
            f"**{stats.get('Portfolios', 0):,}** portfolios  \n"
            f"**{stats.get('Securities', 0):,}** securities  \n"
            f"**{stats.get('Holdings', 0):,}** holdings  \n"
            f"**{stats.get('Sectors', 0):,}** sectors"
        )

    st.markdown("### Example questions")
    for index, example in enumerate(EXAMPLES):
        if st.button(example, key=f"example_{index}", width="stretch"):
            st.session_state.pending_question = example
            st.rerun()

    st.markdown("### Actions")
    action_col_1, action_col_2 = st.columns(2)
    with action_col_1:
        if st.button("Clear chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()
    with action_col_2:
        if st.button("Clear cache", width="stretch"):
            agent.clear_cache()
            st.toast("Agent cache cleared")

    if st.button("Reload agent", width="stretch"):
        get_agent.clear()
        load_stats.clear()
        st.rerun()

    st.caption("Data is loaded in memory from `data/*.csv`.")


# ----------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">PORTFOLIO ANALYTICS</div>
        <h1>Ask your portfolio data anything</h1>
        <p>Natural-language answers over portfolios, holdings, sectors, AUM, and risk metrics.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if stats:
    metric_cols = st.columns(4)
    metric_cols[0].metric("Portfolios", f"{stats.get('Portfolios', 0):,}")
    metric_cols[1].metric("Securities", f"{stats.get('Securities', 0):,}")
    metric_cols[2].metric("Holdings", f"{stats.get('Holdings', 0):,}")
    metric_cols[3].metric("Sectors", f"{stats.get('Sectors', 0):,}")

if not st.session_state.messages:
    st.markdown(
        """
        <div class="empty-state">
            <h3>Start with a question</h3>
            <p>Try "How many portfolios do we have?" or "What are the sector exposures
            for the Tech Innovation Fund?" You can also pick an example from the sidebar.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def ask(question: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Analyzing portfolio data..."):
        try:
            response = agent.answer_question(question)
        except Exception as exc:
            response = {
                "tool": "error",
                "answer": f"Error: {exc}",
                "error": str(exc),
                "columns": [],
                "rows": [],
                "data": {},
                "source": "none",
                "latency_ms": 0.0,
            }
    st.session_state.messages.append({"role": "assistant", "content": response})


pending_question = st.session_state.pop("pending_question", None)
if pending_question:
    ask(str(pending_question))

prompt = st.chat_input(
    "Ask about portfolios, holdings, sectors, AUM, or exposures..."
)
if prompt:
    ask(prompt)

for message in st.session_state.messages:
    role = message.get("role", "assistant")
    with st.chat_message(role, avatar="🧑‍💼" if role == "user" else "📊"):
        if role == "user":
            st.markdown(message.get("content", ""))
        else:
            render_response(message.get("content", {}))
