"""Whitelisted pandas operations the LLM can request."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from financial_rag.data.user_data import extract_top_category


def _reference_date(user_df: pd.DataFrame) -> datetime:
  """Use latest transaction date as reference (falls back to now)."""
  if user_df.empty:
    return datetime.now()
  return user_df["transaction_date"].max().to_pydatetime()


def _parse_period(
  period: str,
  ref_date: datetime | None = None,
  user_df: pd.DataFrame | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
  """Convert period string to (start, end) timestamps."""
  if ref_date is None and user_df is not None:
    ref_date = _reference_date(user_df)
  ref = pd.Timestamp(ref_date or datetime.now())
  period = period.lower().replace(" ", "_")

  if period == "last_month":
    first_of_month = ref.replace(day=1)
    end = first_of_month - timedelta(days=1)
    start = end.replace(day=1)
    return pd.Timestamp(start), pd.Timestamp(end)

  if period == "last_3_months":
    end = ref
    start = ref - pd.DateOffset(months=3)
    return start, end

  if period == "last_6_months":
    end = ref
    start = ref - pd.DateOffset(months=6)
    return start, end

  if period == "last_year":
    end = ref
    start = ref - pd.DateOffset(years=1)
    return start, end

  # default: last month
  return _parse_period("last_month", ref_date)


def _filter_period(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
  mask = (df["transaction_date"] >= start) & (df["transaction_date"] <= end)
  return df[mask]


def top_category_spend(
  user_df: pd.DataFrame,
  period: str = "last_month",
  top_n: int = 5,
) -> dict[str, Any]:
  """Top spending categories for a period."""
  start, end = _parse_period(period, user_df=user_df)
  expenses = _filter_period(user_df[user_df["transaction_amount"] > 0], start, end)
  if expenses.empty:
    return {
      "operation": "top_category_spend",
      "period": period,
      "results": [],
      "total_spend": 0.0,
      "message": f"No expense transactions found for period '{period}'.",
    }

  expenses = expenses.copy()
  expenses["top_category"] = expenses["transaction_category_detail"].apply(extract_top_category)
  grouped = (
    expenses.groupby("top_category")["transaction_amount"]
    .sum()
    .sort_values(ascending=False)
    .head(top_n)
  )
  results = [
    {"category": cat, "amount": round(float(amt), 2)}
    for cat, amt in grouped.items()
  ]
  return {
    "operation": "top_category_spend",
    "period": period,
    "date_range": {"start": start.strftime("%Y-%m-%d"), "end": end.strftime("%Y-%m-%d")},
    "results": results,
    "total_spend": round(float(expenses["transaction_amount"].sum()), 2),
    "top_category": results[0]["category"] if results else None,
  }


def monthly_totals(
  user_df: pd.DataFrame,
  months: int = 6,
) -> dict[str, Any]:
  """Monthly income and expense totals."""
  cutoff = pd.Timestamp(_reference_date(user_df)) - pd.DateOffset(months=months)
  df = user_df[user_df["transaction_date"] >= cutoff].copy()
  if df.empty:
    return {
      "operation": "monthly_totals",
      "months": months,
      "results": [],
      "message": f"No transactions in the last {months} months.",
    }

  df["month"] = df["transaction_date"].dt.to_period("M").astype(str)
  expenses = df[df["transaction_amount"] > 0].groupby("month")["transaction_amount"].sum()
  income = df[df["transaction_amount"] < 0].groupby("month")["transaction_amount"].sum().abs()

  all_months = sorted(set(expenses.index) | set(income.index))
  results = []
  for m in all_months:
    exp = float(expenses.get(m, 0))
    inc = float(income.get(m, 0))
    results.append({
      "month": m,
      "expense": round(exp, 2),
      "income": round(inc, 2),
      "net_savings": round(inc - exp, 2),
    })

  return {"operation": "monthly_totals", "months": months, "results": results}


def category_filter_spend(
  user_df: pd.DataFrame,
  parent_category: str,
  period: str = "last_3_months",
) -> dict[str, Any]:
  """Spending breakdown within a parent category."""
  start, end = _parse_period(period, user_df=user_df)
  expenses = _filter_period(user_df[user_df["transaction_amount"] > 0], start, end).copy()
  expenses["top_category"] = expenses["transaction_category_detail"].apply(extract_top_category)
  filtered = expenses[expenses["top_category"].str.lower() == parent_category.lower()]

  if filtered.empty:
    return {
      "operation": "category_filter_spend",
      "parent_category": parent_category,
      "period": period,
      "results": [],
      "total_spend": 0.0,
      "message": f"No spending found in category '{parent_category}' for period '{period}'.",
    }

  filtered["subcategory"] = filtered["transaction_category_detail"].apply(
    lambda x: str(x).split(" > ")[-1].strip() if " > " in str(x) else str(x)
  )
  grouped = (
    filtered.groupby("subcategory")["transaction_amount"]
    .sum()
    .sort_values(ascending=False)
  )
  results = [
    {"subcategory": sub, "amount": round(float(amt), 2)}
    for sub, amt in grouped.items()
  ]
  return {
    "operation": "category_filter_spend",
    "parent_category": parent_category,
    "period": period,
    "results": results,
    "total_spend": round(float(filtered["transaction_amount"].sum()), 2),
  }


def savings_summary(user_df: pd.DataFrame, months: int = 6) -> dict[str, Any]:
  """Net savings over recent months."""
  data = monthly_totals(user_df, months=months)
  if not data.get("results"):
    return {
      "operation": "savings_summary",
      "months": months,
      "total_income": 0.0,
      "total_expense": 0.0,
      "net_savings": 0.0,
      "is_saving": False,
      "message": data.get("message", "Insufficient data."),
    }

  total_income = sum(r["income"] for r in data["results"])
  total_expense = sum(r["expense"] for r in data["results"])
  net = total_income - total_expense
  return {
    "operation": "savings_summary",
    "months": months,
    "total_income": round(total_income, 2),
    "total_expense": round(total_expense, 2),
    "net_savings": round(net, 2),
    "is_saving": net > 0,
    "monthly_breakdown": data["results"],
  }


OPERATION_REGISTRY: dict[str, Any] = {
  "top_category_spend": top_category_spend,
  "monthly_totals": monthly_totals,
  "category_filter_spend": category_filter_spend,
  "savings_summary": savings_summary,
}


def execute_operation(
  operation: str,
  user_df: pd.DataFrame,
  params: dict | None = None,
) -> dict[str, Any]:
  """Run a whitelisted operation safely."""
  params = params or {}
  if operation not in OPERATION_REGISTRY:
    return {
      "operation": operation,
      "error": f"Unknown operation '{operation}'.",
      "available": list(OPERATION_REGISTRY.keys()),
    }
  fn = OPERATION_REGISTRY[operation]
  return fn(user_df, **params)
