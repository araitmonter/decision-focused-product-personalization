from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_CONSTRAINTS, BusinessConstraints, OptimizerWeights
from src.data.load_data import raw_data_available
from src.evaluation.metrics import (
    business_objective_value,
    category_diversity_at_k,
    expected_margin_at_k,
    expected_revenue_at_k,
    repetitiveness_score,
)
from src.explainability.explanations import add_explanations
from src.models.baselines import model_top_k, popularity_baseline
from src.models.scoring import score_candidates
from src.models.train_model import train_model
from src.optimization.assortment_optimizer import optimize_assortment
from src.visualization.charts import shelf_value_chart


st.set_page_config(page_title="Decision-Focused Product Personalization", layout="wide")

st.markdown(
    """
    <style>
    :root {
      --ink: #1d1d1f;
      --muted: #6e6e73;
      --line: #e5e7eb;
      --soft: #f8fafc;
      --panel: #ffffff;
      --accent: #2563EB;
      --accent-soft: #eff6ff;
      --accent-line: #bfdbfe;
    }
    .stApp { background: #fafafa; color: var(--ink); }
    .block-container { max-width: 1180px; padding-top: 3.2rem; padding-bottom: 2.8rem; }
    h1, h2, h3 { color: #1d1d1f !important; letter-spacing: 0; }
    h1 { font-size: 2.55rem; line-height: 1.06; margin-bottom: .55rem; font-weight: 720; }
    h2 { font-size: 1.08rem; margin-top: 1.1rem; margin-bottom: .65rem; font-weight: 680; }
    h3 { font-size: .95rem; margin-bottom: .5rem; font-weight: 680; }
    div[data-testid="stVerticalBlock"] { gap: .9rem; }
    div[data-testid="stHorizontalBlock"] { gap: 1.15rem; }
    div[data-baseweb="slider"] [role="slider"] { border-color: var(--accent) !important; }
    div[data-baseweb="slider"] div { border-color: var(--accent-line); }
    div[data-testid="stSlider"] label, div[data-testid="stToggle"] label, div[data-testid="stSelectbox"] label {
      color: var(--ink) !important;
      font-size: .82rem !important;
      font-weight: 560 !important;
    }
    div[data-testid="stCaptionContainer"], .muted { color: var(--muted); }

    /* Layout primitives */
    .hero {
      padding: 0 0 1.55rem 0;
      margin-bottom: 1.25rem;
      border-bottom: 1px solid var(--line);
    }
    .hero h1 {
      color: #1d1d1f !important;
      opacity: 1 !important;
      word-break: normal;
      overflow-wrap: normal;
      hyphens: none;
    }
    .hero-copy {
      max-width: 820px;
      color: var(--muted);
      font-size: 1.04rem;
      line-height: 1.52;
    }
    .section-title {
      color: var(--ink);
      font-size: 1.05rem;
      font-weight: 680;
      margin: 1.8rem 0 .75rem 0;
    }
    .muted-text { color: var(--muted); }
    .metric-card, .profile-card, .strategy-card, .product-card, .diagnostic-card, .logic-card, .panel-card, .side-metric-card {
      background: rgba(255,255,255,.86);
      border: 1px solid var(--line);
      border-radius: 16px;
      box-shadow: none;
    }
    .metric-card { padding: 22px 24px; min-height: 128px; }
    .metric-label {
      color: var(--muted);
      font-size: .75rem;
      font-weight: 600;
      letter-spacing: .04em;
      text-transform: uppercase;
    }
    .metric-value {
      color: var(--ink);
      font-size: 1.62rem;
      line-height: 1.15;
      font-weight: 650;
      margin-top: 10px;
    }
    .metric-note { color: var(--muted); font-size: .82rem; margin-top: 6px; line-height: 1.35; }
    .main-grid {
      margin-top: 40px;
    }
    .profile-column, .shelf-column {
      min-width: 0;
    }
    .aligned-section-title {
      color: var(--ink);
      font-size: 1.08rem;
      line-height: 1.2;
      font-weight: 700;
      margin: 0 0 14px 0;
    }
    .panel-card { padding: 18px; margin-bottom: 1rem; }
    .profile-card {
      padding: 20px;
      margin: 12px 0 12px 0;
      border-radius: 16px;
    }
    .profile-row {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      padding: 8px 0;
      border-bottom: 1px solid #f0f0f2;
    }
    .profile-row:last-child { border-bottom: 0; }
    .profile-label { color: var(--muted); font-size: .82rem; }
    .profile-value { color: var(--ink); font-size: .9rem; font-weight: 600; text-align: right; }
    .category-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin: 0 0 12px 0;
    }
    .chip {
      display: inline-block;
      padding: 5px 9px;
      border: 1px solid var(--line);
      border-radius: 999px;
      color: var(--ink);
      background: #fff;
      font-size: .8rem;
    }
    .recent-table-wrap {
      border: 1px solid var(--line);
      border-radius: 12px;
      overflow: hidden;
      background: #ffffff;
    }
    .chart-metric-row {
      margin-bottom: 20px;
    }
    .chart-card {
      padding: 2px 0 0 0;
    }
    .chart-title {
      color: var(--ink);
      font-size: .9rem;
      font-weight: 680;
      margin: 0 0 8px 0;
    }
    .metric-stack {
      display: flex;
      flex-direction: column;
      gap: 20px;
    }
    .side-metric-card {
      padding: 20px;
      min-height: 126px;
      margin-bottom: 14px;
      display: flex;
      flex-direction: column;
      justify-content: center;
    }
    .side-metric-label {
      color: var(--muted);
      font-size: .72rem;
      font-weight: 650;
      letter-spacing: .04em;
      text-transform: uppercase;
      white-space: nowrap;
    }
    .side-metric-value {
      color: var(--ink);
      font-size: 1.55rem;
      line-height: 1.12;
      font-weight: 680;
      margin-top: 9px;
    }
    .side-metric-note {
      color: var(--muted);
      font-size: .8rem;
      line-height: 1.35;
      margin-top: 6px;
    }
    .product-card-grid {
      margin-top: 20px;
    }
    .product-card {
      padding: 20px;
      min-height: 224px;
      display: flex;
      flex-direction: column;
      justify-content: flex-start;
      gap: 12px;
      overflow: hidden;
      border-radius: 16px;
    }
    .product-topline {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
    }
    .product-identity { min-width: 0; }
    .product-title {
      color: var(--ink);
      font-size: .98rem;
      font-weight: 670;
      line-height: 1.25;
      display: -webkit-box;
      -webkit-line-clamp: 2;
      -webkit-box-orient: vertical;
      overflow: hidden;
    }
    .product-subtitle {
      color: var(--muted);
      font-size: .78rem;
      margin-top: 6px;
      line-height: 1.32;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .selected-pill {
      border: 1px solid var(--accent-line);
      border-radius: 999px;
      padding: 4px 9px;
      font-size: .7rem;
      font-weight: 650;
      white-space: nowrap;
      color: var(--accent);
      background: var(--accent-soft);
      flex: 0 0 auto;
    }
    .product-metrics, .metric-chip-row {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
      margin: 12px 0 0 0;
    }
    .tiny-metric, .metric-chip {
      background: var(--soft);
      border-radius: 7px;
      padding: 8px 8px;
      min-width: 0;
      overflow: hidden;
    }
    .tiny-label {
      color: var(--muted);
      font-size: .66rem;
      white-space: nowrap;
      line-height: 1;
      letter-spacing: .01em;
    }
    .tiny-value {
      color: var(--ink);
      font-size: .86rem;
      font-weight: 650;
      margin-top: 6px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .explanation {
      color: var(--muted);
      font-size: .82rem;
      line-height: 1.42;
      min-height: 40px;
      display: -webkit-box;
      -webkit-line-clamp: 2;
      -webkit-box-orient: vertical;
      overflow: hidden;
    }
    .strategy-card {
      padding: 18px;
      min-height: 328px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 14px;
      overflow: hidden;
    }
    .optimized-card { border-color: var(--accent-line); background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%); }
    .strategy-title { color: var(--ink); font-size: 1rem; font-weight: 680; margin-bottom: 4px; }
    .strategy-copy {
      color: var(--muted);
      font-size: .83rem;
      min-height: 38px;
      line-height: 1.38;
      display: -webkit-box;
      -webkit-line-clamp: 2;
      -webkit-box-orient: vertical;
      overflow: hidden;
    }
    .strategy-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 9px;
      margin-top: 0;
    }
    .strategy-items {
      color: var(--muted);
      font-size: .78rem;
      margin-top: 0;
      padding-top: 12px;
      border-top: 1px solid #f0f0f2;
      line-height: 1.55;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .diagnostic-card { padding: 16px; min-height: 118px; }
    .logic-card {
      padding: 22px 24px;
      margin: 1rem 0 1.55rem 0;
      display: grid;
      grid-template-columns: 1.1fr .9fr;
      gap: 24px;
      align-items: center;
    }
    .logic-title { color: var(--ink); font-size: 1rem; font-weight: 680; margin-bottom: 6px; }
    .logic-copy { color: var(--muted); font-size: .88rem; line-height: 1.48; }
    .logic-flow { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; justify-content: flex-end; }
    .flow-pill {
      display: inline-flex;
      align-items: center;
      padding: 6px 9px;
      border-radius: 999px;
      border: 1px solid var(--accent-line);
      background: var(--accent-soft);
      color: var(--accent);
      font-size: .74rem;
      font-weight: 600;
      white-space: nowrap;
    }
    .flow-arrow { color: var(--muted); font-size: .74rem; }
    .empty-card {
      border: 1px dashed var(--line);
      border-radius: 16px;
      padding: 18px;
      color: var(--muted);
      background: #fff;
      font-size: .86rem;
    }
    .strategy-bar {
      padding: 2px 0 4px 0;
    }
    .strategy-header {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 18px;
      margin-bottom: 12px;
    }
    .strategy-title-main {
      color: var(--ink);
      font-size: 1rem;
      font-weight: 700;
      margin-bottom: 3px;
    }
    .strategy-subtitle {
      color: var(--muted);
      font-size: .8rem;
      line-height: 1.35;
      max-width: 660px;
    }
    .strategy-group-title {
      color: var(--ink);
      font-size: .78rem;
      font-weight: 700;
      margin: 4px 0 2px 0;
    }
    .strategy-group-copy {
      color: var(--muted);
      font-size: .72rem;
      line-height: 1.3;
      margin-bottom: 4px;
    }
    .strategy-control {
      min-width: 0;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
      border: 1px solid var(--line);
      border-radius: 16px;
      background: #ffffff;
      box-shadow: none;
    }
    .controls-title {
      color: var(--ink);
      font-size: 1rem;
      font-weight: 700;
      margin-bottom: 3px;
    }
    .controls-subtitle {
      color: var(--muted);
      font-size: .78rem;
      line-height: 1.35;
      margin-bottom: 12px;
    }
    .controls-section {
      padding-top: 4px;
      margin-top: 4px;
    }
    .controls-section + .controls-section {
      border-top: 1px solid #f0f0f2;
      padding-top: 12px;
      margin-top: 10px;
    }
    .controls-section-title {
      color: var(--ink);
      font-size: .78rem;
      font-weight: 680;
      margin-bottom: 2px;
    }
    .controls-section-copy {
      color: var(--muted);
      font-size: .72rem;
      line-height: 1.3;
      margin-bottom: 8px;
    }
    .controls-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px 12px;
    }
    .control-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: -4px;
    }
    .control-label {
      color: var(--ink);
      font-size: .74rem;
      font-weight: 590;
      white-space: nowrap;
    }
    .control-value {
      color: var(--accent);
      background: var(--accent-soft);
      border: 1px solid var(--accent-line);
      border-radius: 999px;
      padding: 2px 6px;
      font-size: .68rem;
      font-weight: 650;
      white-space: nowrap;
      line-height: 1.2;
    }
    div[data-testid="stSlider"] { padding-top: 0; padding-bottom: .12rem; }
    div[data-testid="stSlider"] > label { display: none; }
    div[data-baseweb="slider"] [role="slider"] {
      color: var(--accent) !important;
      border-color: var(--accent) !important;
      background-color: var(--accent) !important;
    }
    div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
      display: none !important;
    }
    div[data-testid="stSelectbox"] { margin-bottom: .1rem; }
    div[data-testid="stCheckbox"] label > div:first-child {
      background-color: var(--accent) !important;
      border-color: var(--accent) !important;
    }
    div[data-testid="stCheckbox"] label > div:first-child > div {
      background-color: #ffffff !important;
    }
    div[data-testid="stMarkdownContainer"] p { margin-bottom: .35rem; }
    div[data-testid="stDataFrame"] { border: 0; border-radius: 10px; overflow: hidden; }
    div[data-testid="stDataFrame"] div[role="grid"] {
      border-color: #eef0f3 !important;
    }
    @media (max-width: 900px) {
      .block-container { padding-top: 2rem; }
      .logic-card { grid-template-columns: 1fr; }
      .logic-flow { justify-content: flex-start; }
      h1 { font-size: 2rem; }
      .main-grid { margin-top: 30px; }
    }
    @media (max-width: 480px) {
      .block-container { padding-top: 2.6rem; }
      h1 { font-size: 1.72rem; line-height: 1.12; }
      .metric-card { min-height: 112px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Preparing personalization system")
def load_artifacts():
    return train_model(save=False)


def money(value: float) -> str:
    return f"${value:,.0f}" if abs(value) >= 100 else f"${value:,.2f}"


def score_label(value: float) -> str:
    if value == 0:
        return "0.00"
    if value < 0.01:
        return "<0.01"
    return f"{value:.2f}"


def metric_card(label: str, value: str, note: str = "") -> None:
    note_html = f"<div class='metric-note'>{html.escape(note)}</div>" if note else ""
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{html.escape(label)}</div>
          <div class="metric-value">{html.escape(value)}</div>
          {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def side_metric_card(label: str, value: str, note: str = "") -> None:
    note_html = f"<div class='side-metric-note'>{html.escape(note)}</div>" if note else ""
    st.markdown(
        f"""
        <div class="side-metric-card">
          <div class="side-metric-label">{html.escape(label)}</div>
          <div class="side-metric-value">{html.escape(value)}</div>
          {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def strategy_metrics(name: str, frame: pd.DataFrame, k: int, weights: OptimizerWeights) -> dict[str, float | str]:
    return {
        "strategy": name,
        "expected_revenue": expected_revenue_at_k(frame, k),
        "expected_margin": expected_margin_at_k(frame, k),
        "diversity": category_diversity_at_k(frame, k),
        "repetitiveness": repetitiveness_score(frame, k),
        "objective": business_objective_value(frame, k, weights),
    }


def strategy_card(title: str, copy: str, frame: pd.DataFrame, k: int, weights: OptimizerWeights) -> None:
    metrics = strategy_metrics(title, frame, k, weights)
    item_ids = ", ".join(frame.head(min(k, 5))["itemid"].astype(str).tolist())
    card_class = "strategy-card optimized-card" if "Optimized" in title else "strategy-card"
    status = "<div class='selected-pill'>Decision layer</div>" if "Optimized" in title else ""
    st.markdown(
        f"""
        <div class="{card_class}">
          <div class="product-topline">
            <div class="strategy-title">{html.escape(title)}</div>
            {status}
          </div>
          <div class="strategy-copy">{html.escape(copy)}</div>
          <div class="strategy-grid">
            <div class="tiny-metric"><div class="tiny-label">Revenue</div><div class="tiny-value">{money(float(metrics["expected_revenue"]))}</div></div>
            <div class="tiny-metric"><div class="tiny-label">Margin</div><div class="tiny-value">{money(float(metrics["expected_margin"]))}</div></div>
            <div class="tiny-metric"><div class="tiny-label">Objective</div><div class="tiny-value">{float(metrics["objective"]):.1f}</div></div>
            <div class="tiny-metric"><div class="tiny-label">Diversity</div><div class="tiny-value">{float(metrics["diversity"]):.2f}</div></div>
            <div class="tiny-metric"><div class="tiny-label">Repetition</div><div class="tiny-value">{float(metrics["repetitiveness"]):.2f}</div></div>
          </div>
          <div class="strategy-items">Top products: {html.escape(item_ids or "No eligible products")}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def product_card(row: pd.Series) -> None:
    title = str(row.get("product_name", "Product"))
    explanation = str(row.get("explanation", "selected from expected value, category, inventory, and repetition signals"))
    selection_label = "Fallback" if row.get("is_threshold_fallback", False) else "Selected"
    st.markdown(
        f"""
        <div class="product-card">
          <div>
            <div class="product-topline">
              <div class="product-identity">
                <div class="product-title">{html.escape(title)}</div>
                <div class="product-subtitle">Product {int(row["itemid"])} · Category {int(row["categoryid"])}</div>
              </div>
              <div class="selected-pill">{selection_label}</div>
            </div>
            <div class="metric-chip-row">
              <div class="metric-chip"><div class="tiny-label">Score</div><div class="tiny-value">{score_label(float(row["predicted_score"]))}</div></div>
              <div class="metric-chip"><div class="tiny-label">Revenue</div><div class="tiny-value">{money(float(row["expected_revenue"]))}</div></div>
              <div class="metric-chip"><div class="tiny-label">Margin</div><div class="tiny-value">{money(float(row["expected_margin"]))}</div></div>
            </div>
          </div>
          <div class="explanation">{html.escape(explanation)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def compact_profile_card(label: str, value: str) -> str:
    return f"<div class='profile-row'><div class='profile-label'>{html.escape(label)}</div><div class='profile-value'>{html.escape(value)}</div></div>"


def control_row(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="strategy-control control-row">
          <div class="control-label">{html.escape(label)}</div>
          <div class="control-value">{html.escape(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def session_value(key: str, default):
    return st.session_state.get(key, default)


artifacts = load_artifacts()
model = artifacts["model"]
catalog = artifacts["catalog"]
events = artifacts["train_events"]
users = events["visitorid"].drop_duplicates().sort_values().tolist()
using_raw_data = raw_data_available()
source = "Retailrocket" if using_raw_data else "Sample fallback"

st.markdown(
    """
    <div class="hero">
      <h1>Decision-Focused Product Personalization</h1>
      <div class="hero-copy">
        A constrained recommendation system that turns customer intent into a commercial product shelf.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

overview_cols = st.columns(4, gap="medium")
with overview_cols[0]:
    metric_card("Data", source, "Ready for local analysis")
with overview_cols[1]:
    metric_card("Customers", f"{events['visitorid'].nunique():,}", "Training window")
with overview_cols[2]:
    metric_card("Products", f"{catalog['itemid'].nunique():,}", "Eligible catalog")
with overview_cols[3]:
    auc = f"{artifacts['auc']:.2f}" if pd.notna(artifacts["auc"]) else "Ready"
    auc_label = "Model AUC" if using_raw_data else "Demo AUC"
    auc_note = "Temporal validation" if using_raw_data else "Sample fallback metric"
    metric_card(auc_label, auc, auc_note)

if not using_raw_data:
    st.caption("Fallback data is for local functionality; Retailrocket results should be generated from the full dataset.")

st.markdown(
    """
    <div class="logic-card">
      <div>
        <div class="logic-title">Decision Logic</div>
        <div class="logic-copy">
          The scoring model estimates customer-product intent. The optimizer converts those scores into a constrained shelf using expected revenue, margin, inventory, category limits, and repetition controls.
        </div>
      </div>
      <div class="logic-flow">
        <span class="flow-pill">Customer behavior</span><span class="flow-arrow">→</span>
        <span class="flow-pill">Scoring model</span><span class="flow-arrow">→</span>
        <span class="flow-pill">Expected value</span><span class="flow-arrow">→</span>
        <span class="flow-pill">Constrained shelf</span><span class="flow-arrow">→</span>
        <span class="flow-pill">Business metrics</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.markdown(
        """
        <div class="strategy-bar">
          <div class="strategy-header">
            <div>
              <div class="strategy-title-main">Strategy Controls</div>
              <div class="strategy-subtitle">Adjust the business objective and shelf constraints before generating the personalized shelf.</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="strategy-group-title">Business priorities</div>
        <div class="strategy-group-copy">Set how the objective values commercial signals and customer experience.</div>
        """,
        unsafe_allow_html=True,
    )
    priority_cols = st.columns(5, gap="small")
    with priority_cols[0]:
        control_row("Revenue", f"{session_value('revenue_priority', 1.0):.2f}")
        revenue = st.slider("Revenue", 0.0, 2.0, 1.0, 0.05, key="revenue_priority", label_visibility="collapsed")
    with priority_cols[1]:
        control_row("Margin", f"{session_value('margin_priority', 0.75):.2f}")
        margin = st.slider("Margin", 0.0, 2.0, 0.75, 0.05, key="margin_priority", label_visibility="collapsed")
    with priority_cols[2]:
        control_row("Repetition", f"{session_value('repetition_penalty', 0.95):.2f}")
        repetition = st.slider("Repetition", 0.0, 2.0, 0.95, 0.05, key="repetition_penalty", label_visibility="collapsed")
    with priority_cols[3]:
        control_row("Diversity", f"{session_value('diversity_weight', 0.5):.2f}")
        diversity = st.slider("Diversity", 0.0, 2.0, 0.5, 0.05, key="diversity_weight", label_visibility="collapsed")
    with priority_cols[4]:
        control_row("Novelty", f"{session_value('novelty_weight', 0.45):.2f}")
        novelty = st.slider("Novelty", 0.0, 2.0, 0.45, 0.05, key="novelty_weight", label_visibility="collapsed")

    st.markdown(
        """
        <div class="strategy-group-title">Shelf constraints</div>
        <div class="strategy-group-copy">Guardrail the shelf with availability, margin, score, revenue, and category limits.</div>
        """,
        unsafe_allow_html=True,
    )
    constraint_cols = st.columns([1, 1, 1, 1, 1, 1.1], gap="small")
    with constraint_cols[0]:
        control_row("Shelf size", str(session_value("shelf_size", 6)))
        k = st.slider("Shelf size", 3, 12, 6, key="shelf_size", label_visibility="collapsed")
    with constraint_cols[1]:
        control_row("Max/category", str(session_value("max_per_category", 2)))
        max_per_category = st.slider("Max/category", 1, 5, 2, key="max_per_category", label_visibility="collapsed")
    with constraint_cols[2]:
        control_row("Min margin", money(float(session_value("min_margin", 4.0))))
        min_margin = st.slider("Min margin", 0.0, float(catalog["margin"].quantile(0.9)), 4.0, 0.5, key="min_margin", label_visibility="collapsed")
    with constraint_cols[3]:
        control_row("Min score", f"{session_value('min_score', DEFAULT_CONSTRAINTS.min_predicted_score):.2f}")
        min_score = st.slider("Min score", 0.0, 0.5, DEFAULT_CONSTRAINTS.min_predicted_score, 0.01, key="min_score", label_visibility="collapsed")
    with constraint_cols[4]:
        control_row("Min revenue", money(float(session_value("min_revenue", DEFAULT_CONSTRAINTS.min_expected_revenue))))
        min_revenue = st.slider("Min revenue", 0.0, float(catalog["price"].quantile(0.5)), DEFAULT_CONSTRAINTS.min_expected_revenue, 0.5, key="min_revenue", label_visibility="collapsed")
    with constraint_cols[5]:
        inventory_value = "On" if session_value("require_inventory", True) else "Off"
        control_row("Inventory", inventory_value)
        require_inventory = st.toggle("Available inventory only", value=True, key="require_inventory", label_visibility="collapsed")

st.markdown("<div class='main-grid'></div>", unsafe_allow_html=True)
control_col, main_col = st.columns([0.30, 0.70], gap="large")

with control_col:
    st.markdown("<div class='profile-column'><div class='aligned-section-title'>Customer Profile</div></div>", unsafe_allow_html=True)
    visitorid = st.selectbox("Customer", users, index=0, label_visibility="collapsed")
    user_events = events[events["visitorid"].eq(visitorid)].merge(catalog[["itemid", "categoryid"]], on="itemid", how="left")
    recent = user_events.tail(6)[["timestamp", "event", "itemid", "categoryid"]]
    top_categories = user_events["categoryid"].value_counts().head(4)
    top_category_share = float(top_categories.iloc[0] / max(len(user_events), 1)) if not top_categories.empty else 0.0
    intent = "Focused" if top_category_share > 0.45 else "Exploratory"
    category_chips = "".join(f"<span class='chip'>Category {int(cat)}</span>" for cat in top_categories.index.tolist())
    profile_html = (
        "<div class='profile-card'>"
        + compact_profile_card("Customer", str(visitorid))
        + compact_profile_card("Intent", intent)
        + compact_profile_card("Unique products", f"{user_events['itemid'].nunique():,}")
        + compact_profile_card("Interactions", f"{len(user_events):,}")
        + "</div>"
    )
    st.markdown(profile_html, unsafe_allow_html=True)
    category_pills = category_chips or '<span class="chip">No category history</span>'
    st.markdown(f"<div class='category-pills'>{category_pills}</div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("<div class='recent-table-wrap'></div>", unsafe_allow_html=True)
        st.dataframe(recent, width="stretch", hide_index=True, height=180)

weights = OptimizerWeights(revenue=revenue, margin=margin, novelty=novelty, diversity=diversity, repetition=repetition)
constraints = BusinessConstraints(
    shelf_size=k,
    max_per_category=max_per_category,
    min_margin=min_margin,
    require_inventory=require_inventory,
    min_predicted_score=min_score,
    min_expected_revenue=min_revenue,
)
scored = score_candidates(model, int(visitorid), events, catalog)
optimized, diagnostics = optimize_assortment(scored, weights, constraints)
optimized = add_explanations(optimized)
topk = model_top_k(scored, k, min_margin)
popular = popularity_baseline(events, catalog, k)

with main_col:
    st.markdown("<div class='shelf-column'><div class='aligned-section-title'>Personalized Shelf</div></div>", unsafe_allow_html=True)
    st.markdown("<div class='chart-metric-row'></div>", unsafe_allow_html=True)
    value_cols = st.columns([0.68, 0.32], gap="medium")
    with value_cols[0]:
        with st.container(border=True):
            st.markdown("<div class='chart-card'><div class='chart-title'>Shelf Value</div></div>", unsafe_allow_html=True)
            st.plotly_chart(
                shelf_value_chart(optimized),
                use_container_width=True,
                config={"displayModeBar": False},
            )
    with value_cols[1]:
        st.markdown("<div class='metric-stack'></div>", unsafe_allow_html=True)
        side_metric_card("Optimized revenue", money(expected_revenue_at_k(optimized, k)), "Expected shelf value")
        side_metric_card("Optimized margin", money(expected_margin_at_k(optimized, k)), "After margin constraint")

    st.markdown("<div class='product-card-grid'></div>", unsafe_allow_html=True)
    product_cols = st.columns(2, gap="medium")
    if optimized.empty:
        st.markdown(
            "<div class='empty-card'>No eligible products match the current constraints. Lower the score, revenue, margin, or inventory filters to broaden the shelf.</div>",
            unsafe_allow_html=True,
        )
    for idx, (_, row) in enumerate(optimized.iterrows()):
        with product_cols[idx % 2]:
            product_card(row)

st.header("Decision Comparison")
comparison_cols = st.columns(3, gap="medium")
with comparison_cols[0]:
    strategy_card("Popularity baseline", "Ranks products by broad catalog demand.", popular, k, weights)
with comparison_cols[1]:
    strategy_card("Model top-K", "Prioritizes predicted customer intent.", topk, k, weights)
with comparison_cols[2]:
    strategy_card("Optimized assortment", "Balances value, margin, diversity, and repetition.", optimized, k, weights)

with st.expander("Technical Diagnostics", expanded=False):
    diag_cols = st.columns(3, gap="medium")
    with diag_cols[0]:
        threshold_note = (
            "Thresholds relaxed"
            if diagnostics.get("thresholds_relaxed")
            else f"Score ≥ {min_score:.2f} · Revenue ≥ {money(min_revenue)}"
        )
        st.markdown(
            f"""
            <div class="diagnostic-card">
              <div class="metric-label">Optimizer</div>
              <div class="metric-value">{html.escape(str(diagnostics.get("optimizer", "available")).title())}</div>
              <div class="metric-note">Selected {int(diagnostics.get("selected_count", 0))} of {k} · {html.escape(threshold_note)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with diag_cols[1]:
        max_category_count = int(diagnostics.get("max_category_count", 0))
        st.markdown(
            f"""
            <div class="diagnostic-card">
              <div class="metric-label">Constraints</div>
              <div class="metric-value">{"Pass" if diagnostics.get("constraints_satisfied") else "Review"}</div>
              <div class="metric-note">Max category count {max_category_count} · limit {max_per_category}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with diag_cols[2]:
        st.markdown(
            f"""
            <div class="diagnostic-card">
              <div class="metric-label">Repetitiveness</div>
              <div class="metric-value">{repetitiveness_score(optimized, k):.2f}</div>
              <div class="metric-note">Lower is cleaner for the customer experience</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if hasattr(model, "feature_importances_"):
        importance = (
            pd.DataFrame({"feature": artifacts["features"], "importance": model.feature_importances_})
            .sort_values("importance", ascending=False)
            .head(10)
        )
        st.dataframe(importance, width="stretch", hide_index=True, height=260)
    else:
        st.caption("Feature importance is unavailable for this model class.")
