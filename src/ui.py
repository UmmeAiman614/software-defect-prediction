"""Consistent Streamlit theme and small presentation helpers.

The module is intentionally presentation-only: it never loads data, trains a
model, or invents a statistic.  Every number rendered by the application still
comes from the verified dataset or the saved evaluation artifacts.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Iterable

import streamlit as st

from .theme import ACCENT, BEIGE, BROWN, MUTED, NAVY, TEAL, TEXT, WHITE


# Human-readable meanings for the 21 KC1 metrics.  These are presentation
# labels, not causal claims and not replacements for the dataset documentation.
FEATURE_GLOSSARY: dict[str, str] = {
    "loc": "Lines of code in the module.",
    "v(g)": "McCabe cyclomatic complexity (number of independent paths).",
    "ev(g)": "McCabe essential complexity (unstructured control flow).",
    "iv(g)": "McCabe design complexity (module calls).",
    "n": "Halstead program length (total operators + operands).",
    "v": "Halstead program volume.",
    "l": "Halstead program level.",
    "d": "Halstead program difficulty.",
    "i": "Halstead intelligence content.",
    "e": "Halstead effort.",
    "b": "Halstead delivered bugs estimate.",
    "t": "Halstead time to program estimate.",
    "lOCode": "Lines of code that are source code.",
    "lOComment": "Lines of code that are comments.",
    "lOBlank": "Blank lines of code.",
    "locCodeAndComment": "Lines containing both code and comments.",
    "uniq_Op": "Number of unique operators.",
    "uniq_Opnd": "Number of unique operands.",
    "total_Op": "Total number of operators.",
    "total_Opnd": "Total number of operands.",
    "branchCount": "Number of branches in the module.",
}


_CSS = """
<style>
:root {
    --navy: #123458;
    --navy-dark: #0B2239;
    --beige: #D4C9BE;
    --off-white: #F1EFEC;
    --white: #FFFFFF;
    --text: #1F2933;
    --muted: #52606D;
    --accent: #A65A3A;
}

/* ---------- Base typography and page spacing ---------- */
html, body, [class*="css"] {
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}
.stApp {
    background: var(--off-white);
    color: var(--text);
}
.block-container {
    max-width: 1280px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}
h1, h2, h3, h4 {
    color: var(--navy);
    letter-spacing: -0.02em;
}
p, li, label, .stMarkdown {
    color: var(--text);
}
a { color: var(--navy); }
hr { border-color: rgba(18, 52, 88, 0.12); }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--navy) 0%, var(--navy-dark) 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 0.75rem;
}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {
    color: var(--off-white);
    border-radius: 10px;
    padding: 0.35rem 0.5rem;
}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {
    background: rgba(212, 201, 190, 0.16);
}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {
    background: rgba(212, 201, 190, 0.23);
    font-weight: 650;
}
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li {
    color: var(--off-white);
}
[data-testid="stSidebar"] label p {
    color: var(--off-white);
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] .stCaption {
    color: var(--beige);
}
[data-testid="stSidebar"] hr {
    border-color: rgba(241, 239, 236, 0.18);
}
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea,
[data-testid="stSidebar"] [data-baseweb="select"] div {
    color: var(--text);
}

.ui-sidebar-brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.25rem 0 0.8rem;
}
.ui-sidebar-mark {
    width: 2.35rem;
    height: 2.35rem;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 12px;
    background: rgba(212, 201, 190, 0.2);
    border: 1px solid rgba(241, 239, 236, 0.25);
    font-size: 1.2rem;
}
.ui-sidebar-name {
    color: var(--off-white);
    font-weight: 750;
    font-size: 1.05rem;
    line-height: 1.15;
}
.ui-sidebar-meta {
    color: var(--beige);
    font-size: 0.74rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-top: 0.15rem;
}

/* ---------- Hero and page headers ---------- */
.ui-hero {
    background:
        radial-gradient(circle at 88% 12%, rgba(212, 201, 190, 0.26), transparent 34%),
        linear-gradient(135deg, var(--navy) 0%, #1B4A74 58%, var(--navy) 100%);
    color: var(--white);
    padding: 2.2rem 2.4rem;
    border-radius: 22px;
    box-shadow: 0 18px 40px rgba(18, 52, 88, 0.18);
    margin-bottom: 1.4rem;
}
.ui-eyebrow {
    color: #8A6D55;
    font-size: 0.73rem;
    font-weight: 750;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.ui-hero .ui-eyebrow { color: var(--beige); }
.ui-hero h1 {
    color: var(--white);
    font-size: 2.35rem;
    line-height: 1.14;
    margin: 0.25rem 0 0.6rem;
    max-width: 22ch;
}
.ui-hero p {
    color: rgba(241, 239, 236, 0.9);
    font-size: 1.02rem;
    line-height: 1.6;
    max-width: 78ch;
    margin: 0;
}
.ui-badge-row { margin-top: 1rem; }
.ui-badge {
    display: inline-block;
    background: rgba(241, 239, 236, 0.12);
    color: var(--off-white);
    border: 1px solid rgba(241, 239, 236, 0.28);
    padding: 0.27rem 0.66rem;
    border-radius: 999px;
    margin: 0.2rem 0.3rem 0.2rem 0;
    font-size: 0.78rem;
    line-height: 1.2;
}
.ui-page-header {
    background: var(--white);
    border: 1px solid rgba(18, 52, 88, 0.12);
    border-left: 6px solid var(--navy);
    border-radius: 16px;
    padding: 1.3rem 1.5rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 8px 24px rgba(18, 52, 88, 0.05);
}
.ui-page-header h1 {
    font-size: 2rem;
    line-height: 1.16;
    margin: 0.2rem 0 0.3rem;
}
.ui-page-subtitle {
    color: var(--muted);
    margin: 0;
    max-width: 82ch;
    line-height: 1.55;
}

/* ---------- Section headings ---------- */
.ui-section-heading {
    margin: 1.25rem 0 0.55rem;
}
.ui-section-title {
    color: var(--navy);
    font-size: 1.28rem;
    font-weight: 750;
    line-height: 1.25;
}
.ui-section-subtitle {
    color: var(--muted);
    font-size: 0.9rem;
    line-height: 1.5;
    margin-top: 0.12rem;
}

/* ---------- Cards, metrics, dataframes and controls ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--white);
    border: 1px solid rgba(18, 52, 88, 0.12) !important;
    border-radius: 16px;
    box-shadow: 0 6px 20px rgba(18, 52, 88, 0.05);
}
[data-testid="stMetric"] {
    background: var(--white);
    border: 1px solid rgba(18, 52, 88, 0.12);
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: 0 4px 14px rgba(18, 52, 88, 0.045);
}
[data-testid="stMetricLabel"] p {
    color: var(--muted);
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.055em;
    text-transform: uppercase;
}
[data-testid="stMetricValue"] {
    color: var(--navy);
    font-weight: 750;
}
[data-testid="stDataFrame"] {
    background: var(--white);
    border: 1px solid rgba(18, 52, 88, 0.12);
    border-radius: 12px;
    overflow: hidden;
}
[data-testid="stImage"] img {
    border-radius: 12px;
}
.stButton > button,
.stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid var(--navy);
    background: var(--white);
    color: var(--navy);
    font-weight: 650;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    background: var(--navy);
    color: var(--white);
    border-color: var(--navy);
}
.stButton > button[kind="primary"] {
    background: var(--navy);
    color: var(--white);
    border-color: var(--navy);
}
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    border-bottom: 1px solid rgba(18, 52, 88, 0.12);
}
.stTabs [data-baseweb="tab"] {
    color: var(--muted);
    border-radius: 8px 8px 0 0;
    padding: 0.5rem 0.8rem;
}
.stTabs [aria-selected="true"] {
    color: var(--navy);
    background: var(--white);
    border-bottom: 2px solid var(--navy);
}
[data-testid="stExpander"] {
    background: var(--white);
    border: 1px solid rgba(18, 52, 88, 0.12);
    border-radius: 12px;
}
[data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid rgba(18, 52, 88, 0.10);
}

/* ---------- Reusable content blocks ---------- */
.ui-step {
    background: var(--white);
    border: 1px solid rgba(18, 52, 88, 0.12);
    border-radius: 14px;
    padding: 0.95rem 1rem;
    min-height: 9.5rem;
    box-shadow: 0 4px 14px rgba(18, 52, 88, 0.04);
}
.ui-step-number {
    width: 1.85rem;
    height: 1.85rem;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 50%;
    background: var(--navy);
    color: var(--white);
    font-size: 0.82rem;
    font-weight: 750;
    margin-bottom: 0.55rem;
}
.ui-step-title {
    color: var(--navy);
    font-weight: 750;
    font-size: 0.92rem;
    margin-bottom: 0.25rem;
}
.ui-step-body {
    color: var(--muted);
    font-size: 0.82rem;
    line-height: 1.45;
}
.ui-empty {
    background: var(--white);
    border: 1px dashed rgba(18, 52, 88, 0.25);
    border-radius: 16px;
    padding: 1.4rem 1.5rem;
    margin: 0.6rem 0 1rem;
}
.ui-empty-icon {
    font-size: 1.7rem;
    margin-bottom: 0.25rem;
}
.ui-empty h3 {
    margin: 0 0 0.25rem;
    font-size: 1.05rem;
}
.ui-empty p {
    color: var(--muted);
    margin: 0;
    line-height: 1.5;
}
.ui-chip {
    display: inline-block;
    background: rgba(212, 201, 190, 0.35);
    color: var(--navy);
    border: 1px solid rgba(18, 52, 88, 0.12);
    padding: 0.12rem 0.5rem;
    border-radius: 999px;
    margin: 0.1rem 0.2rem 0.1rem 0;
    font-size: 0.76rem;
    font-weight: 600;
}
.ui-callout {
    display: flex;
    gap: 0.85rem;
    background: linear-gradient(135deg, #FCFBF9 0%, #F7F4F0 100%);
    border: 1px solid rgba(18, 52, 88, 0.12);
    border-left: 5px solid var(--navy);
    border-radius: 14px;
    padding: 0.95rem 1.1rem;
    margin: 0.45rem 0 0.95rem;
}
.ui-callout-warning {
    border-left-color: var(--accent);
    background: linear-gradient(135deg, #FCF8F5 0%, #F8F0EA 100%);
}
.ui-callout-success {
    border-left-color: #5E7C8B;
    background: linear-gradient(135deg, #F8FBFC 0%, #F1F6F7 100%);
}
.ui-callout-icon {
    font-size: 1.25rem;
    line-height: 1;
    padding-top: 0.08rem;
}
.ui-callout-title {
    color: var(--navy);
    font-weight: 750;
    font-size: 0.95rem;
    margin-bottom: 0.18rem;
}
.ui-callout-body {
    color: var(--muted);
    font-size: 0.89rem;
    line-height: 1.55;
}
.ui-callout-body strong { color: var(--navy); }

/* ---------- "What this page does" guide panel ---------- */
.ui-guide {
    background: linear-gradient(135deg, #FCFBF9 0%, #F5F1EC 100%);
    border: 1px solid rgba(18, 52, 88, 0.12);
    border-left: 5px solid var(--beige);
    border-radius: 14px;
    padding: 0.95rem 1.1rem;
    margin: 0 0 1.15rem;
}
.ui-guide-head {
    display: flex;
    gap: 0.7rem;
    align-items: flex-start;
}
.ui-guide-icon {
    font-size: 1.3rem;
    line-height: 1.3;
}
.ui-guide-title {
    color: var(--navy);
    font-weight: 750;
    font-size: 0.95rem;
    margin-bottom: 0.12rem;
}
.ui-guide-what {
    color: var(--muted);
    font-size: 0.89rem;
    line-height: 1.5;
    margin-bottom: 0.6rem;
    max-width: 90ch;
}
.ui-guide-steps {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
}
.ui-guide-step {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: var(--white);
    border: 1px solid rgba(18, 52, 88, 0.14);
    border-radius: 999px;
    padding: 0.3rem 0.75rem 0.3rem 0.35rem;
    color: var(--text);
    font-size: 0.82rem;
    line-height: 1.3;
}
.ui-guide-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.35rem;
    height: 1.35rem;
    flex: 0 0 1.35rem;
    border-radius: 50%;
    background: var(--navy);
    color: var(--white);
    font-size: 0.7rem;
    font-weight: 750;
}
.ui-soft-note {
    color: var(--muted);
    font-size: 0.86rem;
    line-height: 1.5;
}

/* ---------- Small-screen adjustments ---------- */
@media (max-width: 760px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1rem;
    }
    .ui-hero {
        padding: 1.4rem 1.25rem;
        border-radius: 16px;
    }
    .ui-hero h1 { font-size: 1.7rem; max-width: none; }
    .ui-page-header { padding: 1.1rem 1.15rem; }
    .ui-page-header h1 { font-size: 1.62rem; }
    .ui-page-subtitle { font-size: 0.92rem; }
    [data-testid="stMetric"] { padding: 10px 12px; }
    .ui-step { min-height: auto; }
}
</style>
"""


def apply_theme() -> None:
    """Inject the shared light theme CSS into the current Streamlit page."""
    st.markdown(_CSS, unsafe_allow_html=True)


def apply_chart_style() -> None:
    """Apply a consistent, light chart style for matplotlib/seaborn pages."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", palette=[NAVY, ACCENT, BEIGE, TEAL, BROWN])
    plt.rcParams.update(
        {
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "axes.edgecolor": "#D8D2CB",
            "axes.labelcolor": TEXT,
            "axes.titlecolor": NAVY,
            "text.color": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": "#E6E1DA",
            "grid.alpha": 0.85,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "figure.autolayout": True,
        }
    )


def style_axes(ax):
    """Remove heavy spines and add a light horizontal grid to an axes."""
    ax.figure.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#D8D2CB")
    ax.grid(axis="y", color="#E6E1DA", linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.title.set_color(NAVY)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    return ax


def hero(title: str, subtitle: str, *, eyebrow: str, badges: Iterable[str] = ()) -> None:
    """Render the large Home-page hero card."""
    badge_html = "".join(
        f'<span class="ui-badge">{html.escape(str(badge))}</span>' for badge in badges
    )
    st.markdown(
        f"""
        <section class="ui-hero">
            <div class="ui-eyebrow">{html.escape(eyebrow)}</div>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
            <div class="ui-badge-row">{badge_html}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def page_header(
    title: str,
    subtitle: str,
    *,
    icon: str = "",
    eyebrow: str = "CS-451 · AI Software Defect Prediction",
) -> None:
    """Render a compact, consistent header at the top of an analysis page."""
    icon_html = f"{html.escape(icon)} " if icon else ""
    st.markdown(
        f"""
        <section class="ui-page-header">
            <div class="ui-eyebrow">{html.escape(eyebrow)}</div>
            <h1>{icon_html}{html.escape(title)}</h1>
            <p class="ui-page-subtitle">{html.escape(subtitle)}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str = "") -> None:
    """Render a styled section heading with an optional explanatory line."""
    subtitle_html = (
        f'<div class="ui-section-subtitle">{html.escape(subtitle)}</div>'
        if subtitle
        else ""
    )
    st.markdown(
        f"""
        <div class="ui-section-heading">
            <div class="ui-section-title">{html.escape(title)}</div>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def nav_link(page: str, label: str, *, icon: str = "") -> None:
    """Render a navigation link that also works when a page runs on its own."""
    candidates = [page]
    filename = Path(page).name
    if filename != page:
        candidates.append(filename)
    for candidate in candidates:
        kwargs = {"label": label}
        if icon:
            kwargs["icon"] = icon
        try:
            st.page_link(candidate, **kwargs)
            return
        except Exception:
            continue
    st.caption(f"Open **{label}** from the sidebar.")


def page_guide(what: str, steps: Iterable[str], *, icon: str = "🧭") -> None:
    """Render a short, plain-language "what to do here" panel.

    Keeping this at the top of every page gives first-time users a small,
    consistent set of actions without adding more technical detail.
    """
    step_items = list(steps)
    steps_html = "".join(
        f'<span class="ui-guide-step"><span class="ui-guide-num">{index}</span>'
        f"{html.escape(str(step))}</span>"
        for index, step in enumerate(step_items, start=1)
    )
    st.markdown(
        f"""
        <div class="ui-guide">
            <div class="ui-guide-head">
                <div class="ui-guide-icon">{html.escape(icon)}</div>
                <div>
                    <div class="ui-guide-title">What this page does</div>
                    <div class="ui-guide-what">{html.escape(what)}</div>
                </div>
            </div>
            <div class="ui-guide-steps">{steps_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def workflow_step(number: int, title: str, body: str) -> None:
    """Render one small numbered workflow card (used on the Home page)."""
    st.markdown(
        f"""
        <div class="ui-step">
            <div class="ui-step-number">{int(number)}</div>
            <div class="ui-step-title">{html.escape(title)}</div>
            <div class="ui-step-body">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def empty_state(title: str, body: str, *, icon: str = "📄") -> None:
    """Render a friendly empty state instead of a bare warning."""
    st.markdown(
        f"""
        <div class="ui-empty">
            <div class="ui-empty-icon">{html.escape(icon)}</div>
            <h3>{html.escape(title)}</h3>
            <p>{html.escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def callout(
    title: str,
    body: str,
    *,
    tone: str = "info",
    icon: str = "💡",
) -> None:
    """Render a compact highlighted note without inventing any content.

    ``body`` is escaped, so callers should pass plain text rather than HTML.
    """
    if tone not in {"info", "warning", "success"}:
        raise ValueError(f"Unknown callout tone: {tone}")
    body_html = html.escape(body).replace("\n", "<br>")
    st.markdown(
        f"""
        <div class="ui-callout ui-callout-{tone}">
            <div class="ui-callout-icon">{html.escape(icon)}</div>
            <div>
                <div class="ui-callout-title">{html.escape(title)}</div>
                <div class="ui-callout-body">{body_html}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    """Add a small project identity and workflow hint to the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="ui-sidebar-brand">
                <div class="ui-sidebar-mark">🐞</div>
                <div>
                    <div class="ui-sidebar-name">Defect AI</div>
                    <div class="ui-sidebar-meta">NASA KC1 · CS-451</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**Quick path**")
        st.markdown(
            "**Upload → Predict → Prioritise**\n\n"
            "New here? Open the short guide below."
        )
        nav_link(
            "pages/9_User_Guide.py",
            label="Open the User Guide",
            icon="📖",
        )
        st.divider()
        st.caption(
            "Model estimates support testing decisions. They are not guarantees "
            "and do not replace code review or quality assurance."
        )
