from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def comparison_bar(metrics: pd.DataFrame):
    long = metrics.melt(id_vars="strategy", var_name="metric", value_name="value")
    return px.bar(long, x="metric", y="value", color="strategy", barmode="group", template="plotly_white")


def shelf_value_chart(recommendations: pd.DataFrame):
    fig = go.Figure(
        data=[
            go.Bar(
                x=recommendations["itemid"].astype(str),
                y=recommendations["expected_revenue"],
                name="Expected revenue",
                marker_color="#2563EB",
            ),
            go.Bar(
                x=recommendations["itemid"].astype(str),
                y=recommendations["expected_margin"],
                name="Expected margin",
                marker_color="#9CA3AF",
            ),
        ],
        layout=go.Layout(
            template="plotly_white",
            barmode="group",
            height=240,
            margin=dict(l=4, r=4, t=10, b=4),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                font=dict(size=12, color="#374151"),
            ),
            font=dict(color="#1d1d1f"),
        ),
    )
    fig.update_xaxes(title=None, showgrid=False, tickfont=dict(size=11, color="#6e6e73"))
    fig.update_yaxes(title=None, gridcolor="#f2f2f4", tickfont=dict(size=11, color="#6e6e73"))
    return fig
