"""Output guardrails: hallucination, toxicity, confidence."""

from __future__ import annotations

import re

from financial_rag.config import FLOAT_TOLERANCE

TOXIC_KEYWORDS = [
  "fuck", "shit", "damn", "asshole", "bastard", "bitch", "cunt",
  "nigger", "faggot", "retard",
]

UNCERTAINTY_PHRASES = [
  "i don't have enough data",
  "insufficient data",
  "no data available",
  "cannot determine",
  "i'm not sure",
  "i am not sure",
  "unable to determine",
]


def extract_numbers(text: str) -> list[float]:
  """Extract dollar amounts and plain numbers from text."""
  amounts = re.findall(r"\$[\d,]+(?:\.\d+)?", text)
  plain = re.findall(r"(?<!\$)\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b", text)
  nums = []
  for a in amounts:
    nums.append(float(a.replace("$", "").replace(",", "")))
  for p in plain:
    try:
      nums.append(float(p.replace(",", "")))
    except ValueError:
      pass
  return nums


def collect_grounded_numbers(data_summary: dict) -> set[float]:
  """Recursively collect all numeric values from data_summary."""
  grounded: set[float] = set()

  def _walk(obj):
    if isinstance(obj, (int, float)):
      grounded.add(float(obj))
      grounded.add(round(float(obj), 2))
    elif isinstance(obj, dict):
      for v in obj.values():
        _walk(v)
    elif isinstance(obj, list):
      for item in obj:
        _walk(item)

  _walk(data_summary)
  return grounded


def check_hallucination(response: str, data_summary: dict) -> list[str]:
  """Flag numbers in response not grounded in data_summary."""
  flags: list[str] = []
  if not data_summary:
    return flags

  grounded = collect_grounded_numbers(data_summary)
  if not grounded:
    return flags

  mentioned = extract_numbers(response)
  ungrounded = []
  for num in mentioned:
    if num == 0:
      continue
    if not any(abs(num - g) <= max(FLOAT_TOLERANCE, abs(g) * 0.05) for g in grounded):
      ungrounded.append(num)

  if ungrounded and len(ungrounded) > len(mentioned) * 0.5:
    flags.append("possible_hallucination")

  return flags


def check_toxicity(response: str) -> list[str]:
  lower = response.lower()
  for word in TOXIC_KEYWORDS:
    if re.search(rf"\b{re.escape(word)}\b", lower):
      return ["toxic_content_filtered"]
  return []


def check_confidence(response: str, data_summary: dict) -> tuple[str, list[str]]:
  """Ensure insufficient data is communicated clearly."""
  flags: list[str] = []
  has_empty = (
    data_summary.get("message")
    or data_summary.get("error")
    or (isinstance(data_summary.get("results"), list) and not data_summary["results"])
  )
  if has_empty and "don't have" not in response.lower() and "no " not in response.lower():
    flags.append("confidence_gating_applied")
    response += (
      "\n\nNote: Limited transaction data was available for this query. "
      "Results may be incomplete."
    )
  return response, flags


def sanitize_toxic_content(response: str) -> str:
  for word in TOXIC_KEYWORDS:
    response = re.sub(rf"\b{re.escape(word)}\b", "[filtered]", response, flags=re.IGNORECASE)
  return response


def run_output_guardrails(response: str, data_summary: dict) -> tuple[str, list[str]]:
  flags: list[str] = []

  tox_flags = check_toxicity(response)
  if tox_flags:
    flags.extend(tox_flags)
    response = sanitize_toxic_content(response)

  flags.extend(check_hallucination(response, data_summary))
  response, conf_flags = check_confidence(response, data_summary)
  flags.extend(conf_flags)

  return response, flags
