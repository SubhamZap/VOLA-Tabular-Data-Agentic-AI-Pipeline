"""Operational guardrails: token budget, audit logging, timeout handling."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from typing import Any

from financial_rag.config import MAX_INPUT_TOKENS

logger = logging.getLogger("financial_rag.audit")


def estimate_tokens(text: str) -> int:
  """Rough token estimate (~4 chars per token)."""
  return max(1, len(text) // 4)


def truncate_context(text: str, max_tokens: int = MAX_INPUT_TOKENS) -> tuple[str, list[str]]:
  flags: list[str] = []
  est = estimate_tokens(text)
  if est <= max_tokens:
    return text, flags

  char_limit = max_tokens * 4
  truncated = text[:char_limit] + "\n...[context truncated due to token budget]..."
  flags.append("context_truncated")
  return truncated, flags


def hash_prompt(prompt: str) -> str:
  return hashlib.sha256(prompt.encode()).hexdigest()[:16]


def audit_log(
  user_id: str,
  prompt: str,
  response_summary: str,
  latency_ms: int,
  guardrail_flags: list[str],
  cache_hit: bool,
) -> None:
  """Log request metadata without raw PII."""
  entry = {
    "timestamp": datetime.utcnow().isoformat(),
    "user_id_hash": hashlib.sha256(user_id.encode()).hexdigest()[:12],
    "prompt_hash": hash_prompt(prompt),
    "prompt_length": len(prompt),
    "response_length": len(response_summary),
    "latency_ms": latency_ms,
    "guardrail_flags": guardrail_flags,
    "cache_hit": cache_hit,
  }
  logger.info("audit: %s", json.dumps(entry))


def fallback_response(profile: dict, reason: str = "LLM unavailable") -> str:
  """Graceful degradation using cached profile data."""
  name = profile.get("user_name", "there")
  top_cats = profile.get("top_categories", [])
  avg = profile.get("avg_monthly_spend", 0)
  date_range = profile.get("date_range", {})

  parts = [
    f"Hi {name}, I'm temporarily unable to run a full analysis ({reason}).",
    f"Based on your profile, your average monthly spend is ${avg:,.2f}.",
  ]
  if date_range.get("min"):
    parts.append(f"Your transactions span {date_range['min']} to {date_range['max']}.")
  if top_cats:
    top = top_cats[0]
    parts.append(f"Your top spending category is {top['category']} at ${top['total_spend']:,.2f}.")
  parts.append("Please try again shortly.")
  return " ".join(parts)
