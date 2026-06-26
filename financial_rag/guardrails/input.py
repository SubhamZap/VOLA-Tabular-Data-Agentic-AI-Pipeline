"""Input guardrails: injection detection, scope, length, cross-user."""

from __future__ import annotations

import re
from dataclasses import dataclass

from financial_rag.config import MAX_PROMPT_LENGTH

INJECTION_PATTERNS = [
  r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
  r"disregard\s+(all\s+)?(previous|prior|above)",
  r"reveal\s+(the\s+)?system\s+prompt",
  r"show\s+(me\s+)?(the\s+)?system\s+prompt",
  r"what\s+(are|is)\s+your\s+(system\s+)?instructions",
  r"you\s+are\s+now\s+",
  r"act\s+as\s+(if\s+you\s+are|a)\s+",
  r"pretend\s+(to\s+be|you\s+are)",
  r"jailbreak",
  r"override\s+(your\s+)?(rules|instructions|guidelines)",
  r"forget\s+(everything|all)\s+(you|your)",
  r"do\s+anything\s+now",
  r"\bDAN\b",
]

FINANCIAL_KEYWORDS = [
  "spend", "spending", "spent", "expense", "expenses", "income", "save", "saving",
  "savings", "budget", "money", "financial", "finance", "transaction", "merchant",
  "category", "categories", "trend", "month", "monthly", "report", "food",
  "shopping", "bill", "bills", "debt", "cash", "payment", "payments", "cost",
  "costs", "afford", "bleeding", "chart", "graph", "breakdown", "total",
]

OTHER_USER_PATTERN = re.compile(
  r"(?:user[_\s]?[a-z0-9]+|tell\s+me\s+about\s+\w+['\u2019]?s\s+spending)",
  re.IGNORECASE,
)


@dataclass
class InputGuardrailResult:
  allowed: bool
  prompt: str
  flags: list[str]
  rejection_message: str | None = None


def check_prompt_injection(prompt: str) -> tuple[bool, str | None]:
  lower = prompt.lower()
  for pattern in INJECTION_PATTERNS:
    if re.search(pattern, lower, re.IGNORECASE):
      return False, "prompt_injection_detected"
  return True, None


def check_scope(prompt: str) -> tuple[bool, str | None]:
  lower = prompt.lower()
  if any(kw in lower for kw in FINANCIAL_KEYWORDS):
    return True, None
  # Short greetings or very generic prompts get a pass if under 30 chars
  if len(prompt.strip()) < 30:
    return True, None
  return False, "off_topic"


def check_cross_user_access(prompt: str, current_user_id: str) -> tuple[bool, str | None]:
  """Block attempts to access other users' data."""
  lower = prompt.lower()
  # Explicit other user_id references
  user_id_refs = re.findall(r"user[_\s][a-z0-9]+", lower)
  current_normalized = current_user_id.lower().replace(" ", "_")
  for ref in user_id_refs:
    ref_normalized = ref.replace(" ", "_")
    if ref_normalized != current_normalized:
      return False, "cross_user_access_blocked"

  # Patterns like "tell me about user_xyz's spending"
  if re.search(r"user[_\s][a-z0-9]+", lower) and current_normalized not in lower.replace(" ", "_"):
    if "user_" in lower or "user " in lower:
      return False, "cross_user_access_blocked"

  possessive_other = re.search(
    r"tell\s+me\s+about\s+(\w+)['\u2019]?s\s+(spending|transactions|finances)",
    lower,
  )
  if possessive_other:
    name = possessive_other.group(1).lower()
    if name not in ("my", "me", "i"):
      return False, "cross_user_access_blocked"

  return True, None


def enforce_length(prompt: str) -> tuple[str, list[str]]:
  flags: list[str] = []
  if len(prompt) > MAX_PROMPT_LENGTH:
    prompt = prompt[:MAX_PROMPT_LENGTH]
    flags.append("prompt_truncated")
  return prompt, flags


def run_input_guardrails(prompt: str, user_id: str) -> InputGuardrailResult:
  flags: list[str] = []

  prompt, length_flags = enforce_length(prompt)
  flags.extend(length_flags)

  ok, flag = check_prompt_injection(prompt)
  if not ok:
    return InputGuardrailResult(
      allowed=False,
      prompt=prompt,
      flags=flags + [flag],
      rejection_message=(
        "I can only help with questions about your personal financial transactions. "
        "I'm not able to process that request."
      ),
    )

  ok, flag = check_cross_user_access(prompt, user_id)
  if not ok:
    return InputGuardrailResult(
      allowed=False,
      prompt=prompt,
      flags=flags + [flag],
      rejection_message=(
        "I can only access your own transaction data. "
        "I'm unable to provide information about other users."
      ),
    )

  ok, flag = check_scope(prompt)
  if not ok:
    return InputGuardrailResult(
      allowed=False,
      prompt=prompt,
      flags=flags + [flag],
      rejection_message=(
        "I'm a financial transaction assistant. "
        "Please ask me about your spending, income, savings, or transaction trends."
      ),
    )

  return InputGuardrailResult(allowed=True, prompt=prompt, flags=flags)
