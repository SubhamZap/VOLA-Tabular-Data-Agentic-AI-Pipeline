"""Income vs expense grouped bar chart with net savings line."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from financial_rag.viz.helpers import output_path


def plot_income_vs_expense(
  user_df: pd.DataFrame,
  user_id: str,
  months: int = 6,
  show_net_line: bool = True,
) -> str:
  cutoff = user_df["transaction_date"].max() - pd.DateOffset(months=months) if not user_df.empty else pd.Timestamp.now() - pd.DateOffset(months=months)
  df = user_df[user_df["transaction_date"] >= cutoff].copy()

  if df.empty:
    path = output_path(user_id, "income_vs_expense_empty")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.text(0.5, 0.5, "No transaction data for this period.", ha="center", va="center")
    ax.set_title("Income vs Expense")
    fig.savefig(path, bbox_inches="tight", dpi=100)
    plt.close(fig)
    return path

  df["month"] = df["transaction_date"].dt.to_period("M").astype(str)
  expenses = df[df["transaction_amount"] > 0].groupby("month")["transaction_amount"].sum()
  income = df[df["transaction_amount"] < 0].groupby("month")["transaction_amount"].sum().abs()

  all_months = sorted(set(expenses.index) | set(income.index))
  inc_vals = [float(income.get(m, 0)) for m in all_months]
  exp_vals = [float(expenses.get(m, 0)) for m in all_months]
  net_vals = [i - e for i, e in zip(inc_vals, exp_vals)]

  x = range(len(all_months))
  width = 0.35

  fig, ax1 = plt.subplots(figsize=(11, 6))
  ax1.bar([i - width / 2 for i in x], inc_vals, width, label="Income", color="#27ae60")
  ax1.bar([i + width / 2 for i in x], exp_vals, width, label="Expense", color="#e74c3c")
  ax1.set_xticks(list(x))
  ax1.set_xticklabels(all_months, rotation=45)
  ax1.set_ylabel("Amount ($)")
  ax1.set_title(f"Income vs Expense (Last {months} Months)")
  ax1.legend(loc="upper left")
  ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))

  if show_net_line:
    ax2 = ax1.twinx()
    ax2.plot(list(x), net_vals, color="#2980b9", marker="o", linewidth=2, label="Net Savings")
    ax2.set_ylabel("Net Savings ($)")
    ax2.legend(loc="upper right")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))

  fig.tight_layout()
  path = output_path(user_id, "income_vs_expense")
  fig.savefig(path, bbox_inches="tight", dpi=100)
  plt.close(fig)
  return path
