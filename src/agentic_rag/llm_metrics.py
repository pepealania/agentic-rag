from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any


class LLMCallTracker:
    """Collect per-question LLM call, token, and latency metrics."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._metrics: dict[str, dict[str, Any]] = {}

    def track(self, category: str, request: Callable[[], Any]) -> Any:
        metrics = self._metrics.setdefault(
            category,
            {
                "calls": 0,
                "failed_calls": 0,
                "usage_reported_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "latency_seconds": 0.0,
            },
        )
        metrics["calls"] += 1
        started_at = perf_counter()
        try:
            response = request()
        except Exception:
            metrics["failed_calls"] += 1
            raise
        finally:
            metrics["latency_seconds"] += perf_counter() - started_at

        usage = getattr(response, "usage", None)
        if usage is not None:
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            total_tokens = getattr(usage, "total_tokens", None)
            if prompt_tokens is not None or completion_tokens is not None:
                metrics["usage_reported_calls"] += 1
                if prompt_tokens is not None:
                    metrics["prompt_tokens"] += int(prompt_tokens)
                if completion_tokens is not None:
                    metrics["completion_tokens"] += int(completion_tokens)
                if total_tokens is not None:
                    metrics["total_tokens"] += int(total_tokens)
                elif prompt_tokens is not None and completion_tokens is not None:
                    metrics["total_tokens"] += int(prompt_tokens) + int(
                        completion_tokens
                    )

        return response

    def snapshot(self) -> dict[str, Any]:
        total_calls = sum(item["calls"] for item in self._metrics.values())
        total_failed = sum(
            item["failed_calls"] for item in self._metrics.values()
        )
        total_usage_calls = sum(
            item["usage_reported_calls"] for item in self._metrics.values()
        )

        def token_total(category: str, field: str) -> int | None:
            metrics = self._metrics.get(category, {})
            if not metrics.get("usage_reported_calls"):
                return None
            return int(metrics[field])

        def category_latency(category: str) -> float:
            return round(
                self._metrics.get(category, {}).get("latency_seconds", 0.0),
                4,
            )

        return {
            "calls": total_calls,
            "failed_calls": total_failed,
            "usage_reported_calls": total_usage_calls,
            "prompt_tokens": (
                sum(item["prompt_tokens"] for item in self._metrics.values())
                if total_usage_calls
                else None
            ),
            "completion_tokens": (
                sum(
                    item["completion_tokens"]
                    for item in self._metrics.values()
                )
                if total_usage_calls
                else None
            ),
            "total_tokens": (
                sum(item["total_tokens"] for item in self._metrics.values())
                if total_usage_calls
                else None
            ),
            "latency_seconds": round(
                sum(
                    item["latency_seconds"]
                    for item in self._metrics.values()
                ),
                4,
            ),
            "generation_calls": self._metrics.get("generation", {}).get(
                "calls", 0
            ),
            "generation_prompt_tokens": token_total(
                "generation", "prompt_tokens"
            ),
            "generation_completion_tokens": token_total(
                "generation", "completion_tokens"
            ),
            "generation_total_tokens": token_total(
                "generation", "total_tokens"
            ),
            "generation_latency_seconds": category_latency("generation"),
            "evaluation_calls": self._metrics.get("evaluation", {}).get(
                "calls", 0
            ),
            "evaluation_prompt_tokens": token_total(
                "evaluation", "prompt_tokens"
            ),
            "evaluation_completion_tokens": token_total(
                "evaluation", "completion_tokens"
            ),
            "evaluation_total_tokens": token_total(
                "evaluation", "total_tokens"
            ),
            "evaluation_latency_seconds": category_latency("evaluation"),
        }
