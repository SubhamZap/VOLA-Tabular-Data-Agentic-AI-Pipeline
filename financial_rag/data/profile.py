"""Compute and cache user profile summaries."""

from __future__ import annotations

import pandas as pd

from financial_rag.cache.kv_store import KVStore
from financial_rag.data.user_data import extract_top_category


def compute_profile(user_df: pd.DataFrame) -> dict:
  """Build user profile from transaction DataFrame slice."""
  if user_df.empty:
    return {
      "user_name": user_df["user_name"].iloc[0] if "user_name" in user_df.columns else "Unknown",
      "date_range": {"min": None, "max": None},
      "top_categories": [],
      "avg_monthly_spend": 0.0,
      "transaction_count": 0,
    }

  user_name = user_df["user_name"].iloc[0]
  dates = user_df["transaction_date"]
  expenses = user_df[user_df["transaction_amount"] > 0].copy()
  expenses["top_category"] = expenses["transaction_category_detail"].apply(extract_top_category)

  top_cats = (
    expenses.groupby("top_category")["transaction_amount"]
    .sum()
    .sort_values(ascending=False)
    .head(5)
  )
  top_categories = [
    {"category": cat, "total_spend": round(float(amt), 2)}
    for cat, amt in top_cats.items()
  ]

  expenses["month"] = expenses["transaction_date"].dt.to_period("M")
  monthly = expenses.groupby("month")["transaction_amount"].sum()
  avg_monthly = float(monthly.mean()) if len(monthly) > 0 else 0.0

  return {
    "user_name": user_name,
    "date_range": {
      "min": dates.min().strftime("%Y-%m-%d"),
      "max": dates.max().strftime("%Y-%m-%d"),
    },
    "top_categories": top_categories,
    "avg_monthly_spend": round(avg_monthly, 2),
    "transaction_count": len(user_df),
  }


def get_or_compute_profile(
  cache: KVStore,
  user_id: str,
  user_df: pd.DataFrame,
) -> tuple[dict, bool]:
  """Return (profile, cache_hit)."""
  cached = cache.get_profile(user_id)
  if cached is not None:
    return cached, True
  profile = compute_profile(user_df)
  cache.set_profile(user_id, profile)
  return profile, False
