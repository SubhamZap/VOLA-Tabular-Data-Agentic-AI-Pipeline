"""In-memory KV cache with user-specific key patterns."""

from __future__ import annotations

from typing import Any


class KVStore:
  """Simple in-memory key-value store for user-specific cache entries."""

  def __init__(self) -> None:
    self._store: dict[str, Any] = {}

  def get(self, key: str, default: Any = None) -> Any:
    return self._store.get(key, default)

  def set(self, key: str, value: Any) -> None:
    self._store[key] = value

  def delete(self, key: str) -> None:
    self._store.pop(key, None)

  def has(self, key: str) -> bool:
    return key in self._store

  # --- User-specific helpers ---

  @staticmethod
  def profile_key(user_id: str) -> str:
    return f"user:{user_id}:profile"

  @staticmethod
  def query_history_key(user_id: str) -> str:
    return f"user:{user_id}:query_history"

  @staticmethod
  def viz_state_key(user_id: str) -> str:
    return f"user:{user_id}:viz_state"

  def get_profile(self, user_id: str) -> dict | None:
    return self.get(self.profile_key(user_id))

  def set_profile(self, user_id: str, profile: dict) -> None:
    self.set(self.profile_key(user_id), profile)

  def get_query_history(self, user_id: str) -> list[dict]:
    return self.get(self.query_history_key(user_id), [])

  def append_query_history(
    self,
    user_id: str,
    entry: dict,
    max_entries: int = 5,
  ) -> None:
    history = self.get_query_history(user_id)
    history.append(entry)
    self.set(self.query_history_key(user_id), history[-max_entries:])

  def get_viz_state(self, user_id: str) -> dict | None:
    return self.get(self.viz_state_key(user_id))

  def set_viz_state(self, user_id: str, state: dict) -> None:
    self.set(self.viz_state_key(user_id), state)
