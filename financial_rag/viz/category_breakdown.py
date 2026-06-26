"""Category breakdown donut chart."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from financial_rag.data.user_data import extract_top_category
from financial_rag.viz.helpers import filter_expenses, output_path


def plot_category_breakdown(
  user_df,
  user_id: str,
  period: str = "last_3_months",
  top_n: int = 7,
) -> str:
  expenses = filter_expenses(user_df, period=period)
  if expenses.empty:
    path = output_path(user_id, "category_breakdown_empty")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.text(0.5, 0.5, "No spending data for this period.", ha="center", va="center")
    ax.set_title("Category Breakdown")
    fig.savefig(path, bbox_inches="tight", dpi=100)
    plt.close(fig)
    return path

  expenses = expenses.copy()
  expenses["top_category"] = expenses["transaction_category_detail"].apply(extract_top_category)
  grouped = expenses.groupby("top_category")["transaction_amount"].sum().sort_values(ascending=False)

  top = grouped.head(top_n)
  other = grouped.iloc[top_n:].sum()
  if other > 0:
    top = pd.concat([top, pd.Series({"Other": other})])

  total = top.sum()
  colors = plt.cm.Set3(range(len(top)))

  fig, ax = plt.subplots(figsize=(9, 9))
  wedges, texts, autotexts = ax.pie(
    top.values,
    labels=top.index,
    autopct="%1.1f%%",
    colors=colors,
    pctdistance=0.8,
    wedgeprops=dict(width=0.45, edgecolor="white"),
  )
  ax.text(0, 0, f"${total:,.0f}\nTotal", ha="center", va="center", fontsize=14, fontweight="bold")
  ax.set_title(f"Spending by Category ({period.replace('_', ' ')})")
  fig.tight_layout()

  path = output_path(user_id, "category_breakdown")
  fig.savefig(path, bbox_inches="tight", dpi=100)
  plt.close(fig)
  return path
