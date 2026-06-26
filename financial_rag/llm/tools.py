"""OpenRouter tool schemas for visualization and analysis."""

ANALYSIS_TOOL = {
  "type": "function",
  "function": {
    "name": "run_analysis",
    "description": (
      "Execute a whitelisted pandas analysis on the user's transactions. "
      "Always call this before answering numerical questions."
    ),
    "parameters": {
      "type": "object",
      "properties": {
        "operation": {
          "type": "string",
          "enum": [
            "top_category_spend",
            "monthly_totals",
            "category_filter_spend",
            "savings_summary",
          ],
          "description": "Analysis operation to run.",
        },
        "params": {
          "type": "object",
          "description": "Operation parameters.",
          "properties": {
            "period": {
              "type": "string",
              "description": "Time period: last_month, last_3_months, last_6_months, last_year.",
            },
            "months": {"type": "integer", "description": "Number of months lookback."},
            "top_n": {"type": "integer", "description": "Top N categories."},
            "parent_category": {
              "type": "string",
              "description": "Parent category for category_filter_spend.",
            },
          },
        },
      },
      "required": ["operation"],
    },
  },
}

PLOT_MONTHLY_SPENDING_TREND = {
  "type": "function",
  "function": {
    "name": "plot_monthly_spending_trend",
    "description": (
      "Line chart of monthly spending totals with rolling average overlay. "
      "Use for spending trend questions."
    ),
    "parameters": {
      "type": "object",
      "properties": {
        "user_id": {"type": "string"},
        "months": {"type": "integer", "default": 12, "description": "Lookback months."},
        "category_filter": {
          "type": "string",
          "description": "Optional category filter.",
        },
      },
      "required": ["user_id"],
    },
  },
}

PLOT_CATEGORY_BREAKDOWN = {
  "type": "function",
  "function": {
    "name": "plot_category_breakdown",
    "description": (
      "Donut chart showing proportional category spending split. "
      "Use for 'where is my money going' questions."
    ),
    "parameters": {
      "type": "object",
      "properties": {
        "user_id": {"type": "string"},
        "period": {
          "type": "string",
          "default": "last_3_months",
          "description": "Time window.",
        },
        "top_n": {"type": "integer", "default": 7},
      },
      "required": ["user_id"],
    },
  },
}

PLOT_INCOME_VS_EXPENSE = {
  "type": "function",
  "function": {
    "name": "plot_income_vs_expense",
    "description": (
      "Grouped bar chart of income vs expense with net savings line. "
      "Use for savings and financial health questions."
    ),
    "parameters": {
      "type": "object",
      "properties": {
        "user_id": {"type": "string"},
        "months": {"type": "integer", "default": 6},
        "show_net_line": {"type": "boolean", "default": True},
      },
      "required": ["user_id"],
    },
  },
}

ALL_TOOLS = [
  ANALYSIS_TOOL,
  PLOT_MONTHLY_SPENDING_TREND,
  PLOT_CATEGORY_BREAKDOWN,
  PLOT_INCOME_VS_EXPENSE,
]

TOOL_NAMES = {t["function"]["name"] for t in ALL_TOOLS}
