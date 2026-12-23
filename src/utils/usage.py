
import os
from typing import Any, Optional


def _parse_optional_float_env(var_name: str) -> Optional[float]:
    """Read a non-negative float pricing env var, returning None if unset or invalid."""
    raw = os.getenv(var_name)
    if raw is None or not raw.strip():
        return None

    try:
        value = float(raw.strip())
    except ValueError:
        return None

    if value < 0:
        return None

    return value


def calculate_estimated_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
) -> Optional[float]:
    """
    Calculate estimated LLM cost in USD using configurable environment variables.

    Environment variables (USD per 1,000,000 tokens):
    - GROQ_INPUT_COST_PER_1M_TOKENS
    - GROQ_OUTPUT_COST_PER_1M_TOKENS

    Returns None when pricing configuration is not supplied so no unverified
    or fabricated cost values are emitted.
    """
    input_rate = _parse_optional_float_env("GROQ_INPUT_COST_PER_1M_TOKENS")
    output_rate = _parse_optional_float_env("GROQ_OUTPUT_COST_PER_1M_TOKENS")

    if input_rate is None or output_rate is None:
        return None

    cost = (
        (prompt_tokens / 1_000_000.0) * input_rate
        + (completion_tokens / 1_000_000.0) * output_rate
    )
    return round(cost, 8)


def extract_api_usage(completion: Any) -> dict[str, int]:
    """Extract actual token counts returned by an OpenAI-compatible API call."""
    usage = getattr(completion, "usage", None)
    if not usage:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(
        getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)
    )

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


class UsageTracker:
    """Accumulates actual LLM token usage across multiple calls for a company."""

    def __init__(self) -> None:
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.calls: list[dict[str, Any]] = []

    def record(
        self,
        stage: str,
        usage: dict[str, int],
        model: Optional[str] = None,
    ) -> None:
        """Record actual token counts for a single LLM call."""
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        completion = int(usage.get("completion_tokens", 0) or 0)
        total = int(usage.get("total_tokens", 0) or (prompt + completion))

        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total

        entry: dict[str, Any] = {
            "stage": stage,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
        }
        if model:
            entry["model"] = model
        self.calls.append(entry)

    def summary(self) -> dict[str, Any]:
        """Return the aggregated usage summary including optional cost estimate."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": calculate_estimated_cost_usd(
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
            ),
            "calls": list(self.calls),
        }
