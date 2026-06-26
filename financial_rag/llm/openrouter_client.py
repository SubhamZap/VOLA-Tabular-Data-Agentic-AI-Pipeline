"""OpenRouter LLM client with retry, fallback, and circuit breaker."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from financial_rag.config import (
  CIRCUIT_BREAKER_RESET_SECONDS,
  CIRCUIT_BREAKER_THRESHOLD,
  LLM_MAX_RETRIES,
  LLM_RETRY_BASE_DELAY,
  LLM_TIMEOUT_SECONDS,
  MAX_OUTPUT_TOKENS,
  OPENROUTER_API_KEY,
  OPENROUTER_BASE_URL,
  OPENROUTER_MODELS,
)

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
  content: str = ""
  tool_calls: list[dict] = field(default_factory=list)
  model_used: str = ""
  raw: dict = field(default_factory=dict)


class CircuitBreakerOpen(Exception):
  """Raised when circuit breaker is tripped."""


class OpenRouterClient:
  def __init__(
    self,
    api_key: str | None = None,
    models: list[str] | None = None,
  ) -> None:
    self.api_key = api_key or OPENROUTER_API_KEY
    self.models = models or OPENROUTER_MODELS
    self._consecutive_failures = 0
    self._circuit_open_until: float = 0

  def _check_circuit(self) -> None:
    if time.time() < self._circuit_open_until:
      raise CircuitBreakerOpen("LLM circuit breaker is open due to repeated failures.")
    if self._consecutive_failures >= CIRCUIT_BREAKER_THRESHOLD:
      self._circuit_open_until = time.time() + CIRCUIT_BREAKER_RESET_SECONDS
      self._consecutive_failures = 0
      raise CircuitBreakerOpen("LLM circuit breaker tripped.")

  def _record_success(self) -> None:
    self._consecutive_failures = 0

  def _record_failure(self) -> None:
    self._consecutive_failures += 1

  def chat(
    self,
    messages: list[dict],
    tools: list[dict] | None = None,
    max_tokens: int = MAX_OUTPUT_TOKENS,
  ) -> LLMResponse:
    if not self.api_key:
      raise ValueError("OPENROUTER_API_KEY environment variable is not set.")

    self._check_circuit()
    last_error: Exception | None = None

    for model in self.models:
      for attempt in range(LLM_MAX_RETRIES):
        try:
          response = self._call_api(model, messages, tools, max_tokens)
          self._record_success()
          return response
        except Exception as exc:
          last_error = exc
          delay = LLM_RETRY_BASE_DELAY * (2 ** attempt)
          logger.warning("LLM call failed (model=%s, attempt=%d): %s", model, attempt + 1, exc)
          time.sleep(delay)

      logger.warning("All retries exhausted for model %s, trying fallback.", model)

    self._record_failure()
    raise RuntimeError(f"All LLM models failed. Last error: {last_error}")

  def _call_api(
    self,
    model: str,
    messages: list[dict],
    tools: list[dict] | None,
    max_tokens: int,
  ) -> LLMResponse:
    payload: dict[str, Any] = {
      "model": model,
      "messages": messages,
      "max_tokens": max_tokens,
    }
    if tools:
      payload["tools"] = tools
      payload["tool_choice"] = "auto"

    headers = {
      "Authorization": f"Bearer {self.api_key}",
      "Content-Type": "application/json",
      "HTTP-Referer": "https://github.com/financial-rag",
      "X-Title": "Financial RAG Pipeline",
    }

    with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as client:
      resp = client.post(
        f"{OPENROUTER_BASE_URL}/chat/completions",
        json=payload,
        headers=headers,
      )
      resp.raise_for_status()
      data = resp.json()

    choice = data["choices"][0]
    message = choice["message"]
    tool_calls = []
    for tc in message.get("tool_calls") or []:
      fn = tc.get("function", {})
      args_raw = fn.get("arguments", "{}")
      try:
        args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
      except json.JSONDecodeError:
        args = {}
      tool_calls.append({
        "id": tc.get("id", ""),
        "name": fn.get("name", ""),
        "arguments": args,
      })

    return LLMResponse(
      content=message.get("content") or "",
      tool_calls=tool_calls,
      model_used=model,
      raw=data,
    )

  @property
  def is_circuit_open(self) -> bool:
    return time.time() < self._circuit_open_until
