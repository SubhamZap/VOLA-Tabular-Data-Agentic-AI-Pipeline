"""User data validation and DataFrame filtering."""

from __future__ import annotations

import pandas as pd


class UserNotFoundError(Exception):
  """Raised when user_id does not exist in the DataFrame."""

  def __init__(self, user_id: str) -> None:
    self.user_id = user_id
    super().__init__(f"User '{user_id}' not found in transaction data.")


def validate_user_exists(df: pd.DataFrame, user_id: str) -> None:
  if "user_id" not in df.columns:
    raise ValueError("DataFrame must contain a 'user_id' column.")
  if user_id not in df["user_id"].values:
    raise UserNotFoundError(user_id)


def filter_user_transactions(df: pd.DataFrame, user_id: str) -> pd.DataFrame:
  """Return a copy of rows belonging to the given user."""
  validate_user_exists(df, user_id)
  user_df = df[df["user_id"] == user_id].copy()
  user_df["transaction_date"] = pd.to_datetime(user_df["transaction_date"])
  return user_df.reset_index(drop=True)


def extract_top_category(category_detail: str) -> str:
  """Extract top-level category from hierarchical string."""
  if pd.isna(category_detail) or not category_detail:
    return "Uncategorized"
  return str(category_detail).split(" > ")[0].strip()
