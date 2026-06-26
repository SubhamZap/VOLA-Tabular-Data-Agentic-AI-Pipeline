"""Main TransactionRAGPipeline orchestrator."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import pandas as pd

from financial_rag.cache.kv_store import KVStore
from financial_rag.config import QUERY_HISTORY_MAX_ENTRIES
from financial_rag.data.operations import execute_operation
from financial_rag.data.profile import get_or_compute_profile
from financial_rag.data.user_data import UserNotFoundError, filter_user_transactions
from financial_rag.guardrails.input import run_input_guardrails
from financial_rag.guardrails.operational import audit_log, fallback_response, truncate_context
from financial_rag.guardrails.output import run_output_guardrails
from financial_rag.llm.openrouter_client import CircuitBreakerOpen, OpenRouterClient
from financial_rag.llm.prompts import SYSTEM_PROMPT, build_user_message
from financial_rag.llm.tools import ALL_TOOLS
from financial_rag.viz.category_breakdown import plot_category_breakdown
from financial_rag.viz.income_vs_expense import plot_income_vs_expense
from financial_rag.viz.monthly_trend import plot_monthly_spending_trend

logger = logging.getLogger(__name__)

VIZ_DISPATCH = {
  "plot_monthly_spending_trend": plot_monthly_spending_trend,
  "plot_category_breakdown": plot_category_breakdown,
  "plot_income_vs_expense": plot_income_vs_expense,
}


class TransactionRAGPipeline:
  """Production-grade financial transaction analysis pipeline."""

  def __init__(
    self,
    df: pd.DataFrame,
    cache: KVStore | None = None,
    llm_client: OpenRouterClient | None = None,
  ) -> None:
    self.df = df.copy()
    self.df["transaction_date"] = pd.to_datetime(self.df["transaction_date"])
    self.cache = cache or KVStore()
    self.llm_client = llm_client or OpenRouterClient()

  def run(self, user_id: str, prompt: str) -> dict[str, Any]:
    start = time.time()
    guardrail_flags: list[str] = []
    cache_hit = False

    # Stage 1 — Input guardrails
    input_result = run_input_guardrails(prompt, user_id)
    guardrail_flags.extend(input_result.flags)
    if not input_result.allowed:
      latency = int((time.time() - start) * 1000)
      audit_log(user_id, prompt, input_result.rejection_message or "", latency, guardrail_flags, False)
      return {
        "user_name": None,
        "response": input_result.rejection_message,
        "data_summary": {},
        "visualizations": [],
        "cache_hit": False,
        "latency_ms": latency,
        "guardrail_flags": guardrail_flags,
        "error": None,
      }

    prompt = input_result.prompt

    # Stage 1 — User data fetch
    try:
      user_df = filter_user_transactions(self.df, user_id)
    except UserNotFoundError as exc:
      latency = int((time.time() - start) * 1000)
      return {
        "user_name": None,
        "response": f"User not found: {exc.user_id}",
        "data_summary": {},
        "visualizations": [],
        "cache_hit": False,
        "latency_ms": latency,
        "guardrail_flags": guardrail_flags,
        "error": "user_not_found",
      }

    profile, profile_cached = get_or_compute_profile(self.cache, user_id, user_df)
    cache_hit = profile_cached
    user_name = profile["user_name"]

    # Stage 2 — Context assembly
    history = self.cache.get_query_history(user_id)
    viz_state = self.cache.get_viz_state(user_id)
    user_message = build_user_message(profile, history, viz_state, prompt)
    user_message, trunc_flags = truncate_context(user_message)
    guardrail_flags.extend(trunc_flags)

    messages = [
      {"role": "system", "content": SYSTEM_PROMPT},
      {"role": "user", "content": user_message},
    ]

    # Stage 3 — LLM reasoning + tool dispatch
    data_summary: dict = {}
    visualizations: list[str] = []
    pandas_operation = ""
    llm_response_text = ""
    tool_retry_done = False

    try:
      llm_result = self._call_llm_with_retry(messages)
      llm_response_text, data_summary, visualizations, pandas_operation, viz_state = (
        self._process_llm_response(llm_result, user_id, user_df, messages)
      )
    except (CircuitBreakerOpen, RuntimeError, ValueError) as exc:
      logger.warning("LLM unavailable: %s", exc)
      guardrail_flags.append("llm_fallback")
      data_summary = self._deterministic_analysis(prompt, user_df)
      pandas_operation = data_summary.get("operation", "")
      llm_response_text = self._narrate_from_data(data_summary, profile)
    except Exception as exc:
      if not tool_retry_done:
        tool_retry_done = True
        try:
          llm_result = self._call_llm_with_retry(messages)
          llm_response_text, data_summary, visualizations, pandas_operation, viz_state = (
            self._process_llm_response(llm_result, user_id, user_df, messages)
          )
        except Exception:
          guardrail_flags.append("malformed_llm_output")
          data_summary = self._deterministic_analysis(prompt, user_df)
          pandas_operation = data_summary.get("operation", "")
          llm_response_text = self._narrate_from_data(data_summary, profile)
      else:
        guardrail_flags.append("llm_fallback")
        data_summary = self._deterministic_analysis(prompt, user_df)
        pandas_operation = data_summary.get("operation", "")
        llm_response_text = self._narrate_from_data(data_summary, profile)

    # Supplement with deterministic analysis if LLM produced no data
    if not data_summary or data_summary == {}:
      data_summary = self._deterministic_analysis(prompt, user_df)
      pandas_operation = data_summary.get("operation", "")

    # Auto-generate charts if LLM didn't but prompt implies them
    if not visualizations:
      visualizations, viz_state = self._auto_visualizations(prompt, user_id, user_df, viz_state)

    # Stage 4 — Output guardrails
    response, out_flags = run_output_guardrails(llm_response_text or self._narrate_from_data(data_summary, profile), data_summary)
    guardrail_flags.extend(out_flags)

    # Update cache
    if pandas_operation or data_summary:
      self.cache.append_query_history(
        user_id,
        {
          "prompt": prompt,
          "pandas_operation": pandas_operation,
          "result_summary": str(data_summary)[:500],
        },
        max_entries=QUERY_HISTORY_MAX_ENTRIES,
      )
    if viz_state:
      self.cache.set_viz_state(user_id, viz_state)

    latency = int((time.time() - start) * 1000)
    audit_log(user_id, prompt, response[:200], latency, guardrail_flags, cache_hit)

    return {
      "user_name": user_name,
      "response": response,
      "data_summary": data_summary,
      "visualizations": visualizations,
      "cache_hit": cache_hit,
      "latency_ms": latency,
      "guardrail_flags": guardrail_flags,
    }

  def _call_llm_with_retry(self, messages: list[dict]):
    return self.llm_client.chat(messages, tools=ALL_TOOLS)

  def _process_llm_response(self, llm_result, user_id, user_df, messages):
    data_summary: dict = {}
    visualizations: list[str] = []
    pandas_operation = ""
    viz_state = self.cache.get_viz_state(user_id)
    response_text = llm_result.content or ""

    tool_calls = llm_result.tool_calls
    if tool_calls:
      tool_results = []
      for tc in tool_calls:
        name = tc["name"]
        args = tc.get("arguments", {})
        if not isinstance(args, dict):
          try:
            args = json.loads(args)
          except (json.JSONDecodeError, TypeError):
            args = {}

        args["user_id"] = user_id

        if name == "run_analysis":
          op = args.get("operation", "")
          params = args.get("params", {})
          data_summary = execute_operation(op, user_df, params)
          pandas_operation = f"{op}({params})"
          tool_results.append({"tool": name, "result": data_summary})
        elif name in VIZ_DISPATCH:
          path = self._dispatch_viz(name, user_df, args)
          visualizations.append(path)
          viz_state = {"chart_type": name, "params": args, "path": path}
          tool_results.append({"tool": name, "result": {"path": path}})

      # Follow-up call for narrative if we had tool calls but no text
      if tool_calls and not response_text.strip():
        followup_messages = messages + [
          {"role": "assistant", "content": None, "tool_calls": [
            {
              "id": tc.get("id", f"call_{i}"),
              "type": "function",
              "function": {"name": tc["name"], "arguments": json.dumps(tc.get("arguments", {}))},
            }
            for i, tc in enumerate(tool_calls)
          ]},
        ]
        for i, tr in enumerate(tool_results):
          followup_messages.append({
            "role": "tool",
            "tool_call_id": tool_calls[i].get("id", f"call_{i}"),
            "content": json.dumps(tr["result"], default=str),
          })
        try:
          followup = self.llm_client.chat(followup_messages, tools=ALL_TOOLS)
          response_text = followup.content or response_text
        except Exception:
          response_text = self._narrate_from_data(data_summary, {"user_name": user_df["user_name"].iloc[0]})

    return response_text, data_summary, visualizations, pandas_operation, viz_state

  def _dispatch_viz(self, name: str, user_df: pd.DataFrame, args: dict) -> str:
    fn = VIZ_DISPATCH[name]
    kwargs = {k: v for k, v in args.items() if k != "user_id"}
    return fn(user_df, args["user_id"], **kwargs)

  def _deterministic_analysis(self, prompt: str, user_df: pd.DataFrame) -> dict:
    """Rule-based analysis when LLM is unavailable."""
    lower = prompt.lower()
    if any(w in lower for w in ("saving", "save", "bleeding", "income")):
      return execute_operation("savings_summary", user_df, {"months": 6})
    if any(w in lower for w in ("trend", "over time", "changed")):
      return execute_operation("monthly_totals", user_df, {"months": 12})
    if "food" in lower:
      return execute_operation("category_filter_spend", user_df, {"parent_category": "Food", "period": "last_3_months"})
    return execute_operation("top_category_spend", user_df, {"period": "last_month", "top_n": 5})

  def _auto_visualizations(self, prompt, user_id, user_df, viz_state):
    paths: list[str] = []
    lower = prompt.lower()
    state = viz_state

    if any(w in lower for w in ("trend", "over time", "changed")):
      path = plot_monthly_spending_trend(user_df, user_id)
      paths.append(path)
      state = {"chart_type": "plot_monthly_spending_trend", "params": {"months": 12}, "path": path}
    elif any(w in lower for w in ("saving", "save", "bleeding", "income")):
      path = plot_income_vs_expense(user_df, user_id, show_net_line=True)
      paths.append(path)
      state = {"chart_type": "plot_income_vs_expense", "params": {"months": 6}, "path": path}
    elif any(w in lower for w in ("most", "category", "where", "going", "spend", "spent")):
      path = plot_category_breakdown(user_df, user_id, period="last_month")
      paths.append(path)
      state = {"chart_type": "plot_category_breakdown", "params": {"period": "last_month"}, "path": path}
    elif any(w in lower for w in ("report", "full", "overview", "doing")):
      paths.append(plot_income_vs_expense(user_df, user_id))
      paths.append(plot_category_breakdown(user_df, user_id))
      paths.append(plot_monthly_spending_trend(user_df, user_id))
      state = {"chart_type": "full_report", "params": {}, "path": paths[-1]}

    return paths, state

  def _narrate_from_data(self, data_summary: dict, profile: dict) -> str:
    name = profile.get("user_name", "there")
    op = data_summary.get("operation", "")

    if op == "top_category_spend":
      top = data_summary.get("top_category")
      total = data_summary.get("total_spend", 0)
      period = data_summary.get("period", "the period")
      if top:
        return (
          f"Hi {name}, during {period.replace('_', ' ')}, you spent a total of ${total:,.2f}. "
          f"Your top category was {top}."
        )
      return data_summary.get("message", f"Hi {name}, no spending data found for that period.")

    if op == "savings_summary":
      net = data_summary.get("net_savings", 0)
      if data_summary.get("is_saving"):
        return f"Hi {name}, over the last {data_summary.get('months', 6)} months you've saved ${net:,.2f} overall. Keep it up!"
      return f"Hi {name}, over the last {data_summary.get('months', 6)} months you're running a deficit of ${abs(net):,.2f}. Consider reviewing your top spending categories."

    if op == "monthly_totals":
      results = data_summary.get("results", [])
      if results:
        latest = results[-1]
        return (
          f"Hi {name}, in {latest['month']} you earned ${latest['income']:,.2f} "
          f"and spent ${latest['expense']:,.2f} (net: ${latest['net_savings']:,.2f})."
        )

    if data_summary.get("message"):
      return f"Hi {name}, {data_summary['message']}"

    return f"Hi {name}, here's a summary of your financial data based on your transactions."
