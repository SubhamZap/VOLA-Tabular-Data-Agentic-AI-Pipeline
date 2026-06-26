"""Shared helpers for visualization modules."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from financial_rag.config import OUTPUT_DIR
from financial_rag.data.operations import _parse_period
from financial_rag.data.user_data import extract_top_category


def ensure_output_dir() -> None:
  OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def output_path(user_id: str, chart_name: str) -> str:
  ensure_output_dir()
  safe_id = user_id.replace("/", "_")
  ts = datetime.now().strftime("%Y%m%d_%H%M%S")
  path = OUTPUT_DIR / f"{safe_id}_{chart_name}_{ts}.png"
  return str(path)


def filter_expenses(
  user_df: pd.DataFrame,
  months: int | None = None,
  period: str | None = None,
  category_filter: str | None = None,
) -> pd.DataFrame:
  expenses = user_df[user_df["transaction_amount"] > 0].copy()
  ref = user_df["transaction_date"].max() if not user_df.empty else pd.Timestamp.now()
  if period:
    start, end = _parse_period(period, user_df=user_df)
    expenses = expenses[
      (expenses["transaction_date"] >= start) & (expenses["transaction_date"] <= end)
    ]
  elif months:
    cutoff = ref - pd.DateOffset(months=months)
    expenses = expenses[expenses["transaction_date"] >= cutoff]

  if category_filter:
    expenses["top_category"] = expenses["transaction_category_detail"].apply(extract_top_category)
    expenses = expenses[expenses["top_category"].str.lower() == category_filter.lower()]

  return expenses
