"""Monthly spending trend line chart with rolling average."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from financial_rag.viz.helpers import filter_expenses, output_path


def plot_monthly_spending_trend(
  user_df: pd.DataFrame,
  user_id: str,
  months: int = 12,
  category_filter: str | None = None,
) -> str:
  expenses = filter_expenses(user_df, months=months, category_filter=category_filter)
  if expenses.empty:
    path = output_path(user_id, "monthly_trend_empty")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.text(0.5, 0.5, "No spending data for this period.", ha="center", va="center")
    ax.set_title("Monthly Spending Trend")
    fig.savefig(path, bbox_inches="tight", dpi=100)
    plt.close(fig)
    return path

  expenses = expenses.copy()
  expenses["month"] = expenses["transaction_date"].dt.to_period("M").astype(str)
  monthly = expenses.groupby("month")["transaction_amount"].sum().sort_index()
  rolling = monthly.rolling(window=3, min_periods=1).mean()

  fig, ax = plt.subplots(figsize=(10, 5))
  ax.plot(monthly.index, monthly.values, marker="o", label="Monthly Spend", color="#e74c3c")
  ax.plot(rolling.index, rolling.values, linestyle="--", label="3-Month Rolling Avg", color="#3498db")
  ax.set_xlabel("Month")
  ax.set_ylabel("Spending ($)")
  title = "Monthly Spending Trend"
  if category_filter:
    title += f" — {category_filter}"
  ax.set_title(title)
  ax.legend()
  ax.tick_params(axis="x", rotation=45)
  ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
  fig.tight_layout()

  path = output_path(user_id, "monthly_trend")
  fig.savefig(path, bbox_inches="tight", dpi=100)
  plt.close(fig)
  return path
