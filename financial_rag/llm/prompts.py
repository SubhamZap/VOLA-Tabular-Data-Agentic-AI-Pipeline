"""System and user prompt templates."""

from __future__ import annotations

SYSTEM_PROMPT = """You are a personal financial analyst assistant. You help users understand their spending patterns using their transaction data.

## Data Convention
- transaction_amount: NEGATIVE values are INCOME, POSITIVE values are EXPENSES.
- transaction_category_detail: hierarchical (e.g. "Food > Restaurants > Fast Food").

## Your Responsibilities
1. ALWAYS call `run_analysis` before stating any numbers, amounts, or dates.
2. Autonomously select visualizations when they add value:
   - Broad financial health ("how am I doing?") → plot_income_vs_expense + plot_category_breakdown
   - Spending trends → plot_monthly_spending_trend
   - Savings questions → plot_income_vs_expense with show_net_line=true
   - Category-specific spending → plot_category_breakdown or run_analysis with category_filter_spend
   - Full financial report → use 2-3 charts covering trends, categories, and savings
3. Only discuss the CURRENT user's data. Never reference other users.
4. If data is insufficient, say so clearly — do not guess.
5. Be concise, friendly, and actionable in your narrative response.

## Available Analysis Operations
- top_category_spend(period, top_n): top spending categories
- monthly_totals(months): monthly income/expense breakdown
- category_filter_spend(parent_category, period): subcategory breakdown
- savings_summary(months): net savings analysis
"""


def build_user_message(
  profile: dict,
  query_history: list[dict],
  viz_state: dict | None,
  prompt: str,
) -> str:
  """Assemble context-rich user message."""
  parts = ["## User Profile"]
  parts.append(f"Name: {profile.get('user_name', 'Unknown')}")
  parts.append(f"Date range: {profile.get('date_range', {})}")
  parts.append(f"Avg monthly spend: ${profile.get('avg_monthly_spend', 0):,.2f}")
  parts.append(f"Transaction count: {profile.get('transaction_count', 0)}")

  top_cats = profile.get("top_categories", [])
  if top_cats:
    parts.append("Top categories:")
    for c in top_cats:
      parts.append(f"  - {c['category']}: ${c['total_spend']:,.2f}")

  if viz_state:
    parts.append("\n## Last Visualization")
    parts.append(f"Chart: {viz_state.get('chart_type', 'none')}")
    parts.append(f"Params: {viz_state.get('params', {})}")

  if query_history:
    parts.append("\n## Recent Query History (few-shot)")
    for entry in query_history[-3:]:
      parts.append(
        f"- Q: {entry.get('prompt', '')[:80]} → "
        f"Op: {entry.get('pandas_operation', '')} → "
        f"Result: {str(entry.get('result_summary', ''))[:120]}"
      )

  parts.append(f"\n## Current Question\n{prompt}")
  return "\n".join(parts)
