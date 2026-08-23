"""
visualization.py
==================
Interactive Plotly charts for the toolkit:

- plot_efficient_frontier(): the risk/return plane with the efficient
  frontier curve, individual assets, the max-Sharpe and min-volatility
  portfolios, and your own current portfolio all plotted together.
- plot_correlation_heatmap(): an interactive correlation matrix heatmap.

These return Plotly Figure objects, so you can call .show() (opens in a
browser tab), .write_html(...) (saves a standalone interactive HTML file),
or embed them directly in a Jupyter notebook / future Streamlit app.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def plot_efficient_frontier(
    frontier_df: pd.DataFrame,
    current_portfolio: dict | None = None,
    max_sharpe: dict | None = None,
    min_vol: dict | None = None,
    asset_points: pd.DataFrame | None = None,
) -> go.Figure:
    """
    Builds an interactive risk/return scatter plot.

    Parameters
    ----------
    frontier_df : pd.DataFrame
        Output of optimization.efficient_frontier() -- needs
        'target_return' and 'volatility' columns.
    current_portfolio : dict, optional
        {"return": ..., "volatility": ...} for your own chosen weights.
        This is the point to recompute and re-plot whenever weights change.
    max_sharpe, min_vol : dict, optional
        Outputs of optimization.max_sharpe_portfolio() / min_volatility_portfolio().
    asset_points : pd.DataFrame, optional
        DataFrame indexed by ticker with 'return' and 'volatility' columns,
        for plotting each individual asset as its own point.
    """
    fig = go.Figure()

    # The frontier itself: the boundary of what's achievable.
    fig.add_trace(
        go.Scatter(
            x=frontier_df["volatility"],
            y=frontier_df["target_return"],
            mode="lines",
            name="Efficient Frontier",
            line=dict(color="rgba(31,119,180,0.9)", width=3),
            hovertemplate="Return: %{y:.2%}<br>Volatility: %{x:.2%}<extra></extra>",
        )
    )

    # Individual assets, for context -- shows how much diversification is
    # actually buying you versus holding any single name.
    if asset_points is not None:
        fig.add_trace(
            go.Scatter(
                x=asset_points["volatility"],
                y=asset_points["return"],
                mode="markers+text",
                name="Individual Assets",
                text=asset_points.index,
                textposition="top center",
                marker=dict(size=9, color="gray"),
                hovertemplate="%{text}<br>Return: %{y:.2%}<br>Volatility: %{x:.2%}<extra></extra>",
            )
        )

    if max_sharpe is not None:
        fig.add_trace(
            go.Scatter(
                x=[max_sharpe["volatility"]],
                y=[max_sharpe["return"]],
                mode="markers",
                name="Max Sharpe",
                marker=dict(size=16, color="gold", symbol="star", line=dict(width=1, color="black")),
                hovertemplate="Max Sharpe portfolio<br>Return: %{y:.2%}<br>Volatility: %{x:.2%}<extra></extra>",
            )
        )

    if min_vol is not None:
        fig.add_trace(
            go.Scatter(
                x=[min_vol["volatility"]],
                y=[min_vol["return"]],
                mode="markers",
                name="Min Volatility",
                marker=dict(size=14, color="green", symbol="diamond", line=dict(width=1, color="black")),
                hovertemplate="Min Volatility portfolio<br>Return: %{y:.2%}<br>Volatility: %{x:.2%}<extra></extra>",
            )
        )

    # Your own portfolio -- the point you'll want to recompute and refresh
    # every time you change weights (this becomes "live" once wired up to
    # sliders in Jupyter, or to Streamlit later).
    if current_portfolio is not None:
        fig.add_trace(
            go.Scatter(
                x=[current_portfolio["volatility"]],
                y=[current_portfolio["return"]],
                mode="markers",
                name="Your Portfolio",
                marker=dict(size=18, color="red", symbol="x", line=dict(width=2, color="black")),
                hovertemplate="Your Portfolio<br>Return: %{y:.2%}<br>Volatility: %{x:.2%}<extra></extra>",
            )
        )

    fig.update_layout(
        title="Efficient Frontier",
        xaxis_title="Annualized Volatility (Risk)",
        yaxis_title="Annualized Expected Return",
        xaxis_tickformat=".1%",
        yaxis_tickformat=".1%",
        template="plotly_white",
        hovermode="closest",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    return fig


def plot_risk_contribution(summary_df: pd.DataFrame) -> go.Figure:
    """
    Grouped bar chart: portfolio weight vs. share of total risk contributed,
    per asset (input: output of risk_contribution.risk_contribution_summary()).

    This is the single most useful chart for spotting hidden concentration:
    if a ticker's red bar (risk) towers over its blue bar (weight), that
    holding is a bigger risk driver than its allocation size suggests --
    usually because it's highly correlated with the rest of the portfolio.
    """
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=summary_df.index,
            y=summary_df["weight"],
            name="Portfolio Weight",
            marker_color="rgba(31,119,180,0.75)",
            hovertemplate="%{x}<br>Weight: %{y:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=summary_df.index,
            y=summary_df["pct_risk_contribution"],
            name="% of Total Risk",
            marker_color="rgba(214,39,40,0.75)",
            hovertemplate="%{x}<br>Risk contribution: %{y:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Portfolio Weight vs. Risk Contribution",
        yaxis_title="Share of Portfolio",
        yaxis_tickformat=".0%",
        barmode="group",
        template="plotly_white",
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
    )
    return fig


def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """
    Interactive correlation matrix heatmap.

    Colorscale is centered at 0 (RdBu, zmid=0) so blue = positive
    correlation, red = negative correlation, white = uncorrelated --
    negative/near-zero (red/white) cells are exactly where diversification
    benefit is hiding.
    """
    fig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale="RdBu",
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
            hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(title="Correlation Matrix", template="plotly_white")
    return fig
