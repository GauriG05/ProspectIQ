import math
import os
from datetime import UTC, datetime
from typing import Any

# Primary pricing env vars (USD per 1,000,000 tokens).
INPUT_COST_ENV = "LLM_INPUT_COST_PER_1M_TOKENS"
OUTPUT_COST_ENV = "LLM_OUTPUT_COST_PER_1M_TOKENS"

# Backward-compatible legacy env var names.
LEGACY_INPUT_COST_ENV = "GROQ_INPUT_COST_PER_1M_TOKENS"
LEGACY_OUTPUT_COST_ENV = "GROQ_OUTPUT_COST_PER_1M_TOKENS"


def _parse_optional_price_env(primary_var: str, fallback_var: str) -> float | None:
    """
    Read a non-negative, finite float pricing env var.

    Checks `primary_var` first, then `fallback_var`. Returns None if unset,
    empty, non-numeric, NaN, infinite, or negative so invalid pricing never
    produces misleading cost numbers.
    """
    raw = os.getenv(primary_var)
    if raw is None or not raw.strip():
        raw = os.getenv(fallback_var)

    if raw is None or not raw.strip():
        return None

    try:
        value = float(raw.strip())
    except ValueError:
        return None

    if not math.isfinite(value) or value < 0:
        return None

    return value


def get_configured_pricing() -> tuple[float | None, float | None]:
    """Return configured (input_rate_per_1m, output_rate_per_1m) in USD."""
    input_rate = _parse_optional_price_env(INPUT_COST_ENV, LEGACY_INPUT_COST_ENV)
    output_rate = _parse_optional_price_env(OUTPUT_COST_ENV, LEGACY_OUTPUT_COST_ENV)
    return input_rate, output_rate


def calculate_estimated_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    usage_available: bool = True,
) -> float | None:
    """
    Calculate estimated LLM API cost in USD from configurable environment variables.

    Formula:
        input_cost = (input_tokens / 1_000_000) * LLM_INPUT_COST_PER_1M_TOKENS
        output_cost = (output_tokens / 1_000_000) * LLM_OUTPUT_COST_PER_1M_TOKENS
        estimated_cost_usd = input_cost + output_cost

    Legacy fallback env vars GROQ_INPUT_COST_PER_1M_TOKENS and
    GROQ_OUTPUT_COST_PER_1M_TOKENS are supported if the primary names are unset.

    Returns None when pricing configuration is missing/invalid or when actual
    provider token usage metadata is unavailable.
    """
    if not usage_available:
        return None

    input_rate, output_rate = get_configured_pricing()
    if input_rate is None or output_rate is None:
        return None

    safe_input = max(0, int(prompt_tokens or 0))
    safe_output = max(0, int(completion_tokens or 0))

    input_cost = (safe_input / 1_000_000.0) * input_rate
    output_cost = (safe_output / 1_000_000.0) * output_rate
    return round(input_cost + output_cost, 8)


def extract_api_usage(completion: Any) -> dict[str, Any]:
    """
    Extract actual token counts returned by an OpenAI-compatible API call.

    Never fabricates token estimates from character counts when provider usage
    metadata is missing; instead marks `usage_available=False`.
    """
    usage = getattr(completion, "usage", None)
    if usage is None:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "usage_available": False,
        }

    raw_prompt = getattr(usage, "prompt_tokens", None)
    raw_completion = getattr(usage, "completion_tokens", None)
    raw_total = getattr(usage, "total_tokens", None)

    if raw_prompt is None and raw_completion is None and raw_total is None:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "usage_available": False,
        }

    prompt_tokens = max(0, int(raw_prompt or 0))
    completion_tokens = max(0, int(raw_completion or 0))
    total_tokens = (
        max(0, int(raw_total))
        if raw_total is not None
        else prompt_tokens + completion_tokens
    )

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "usage_available": True,
    }


class UsageTracker:
    """Accumulates actual LLM token usage and estimated costs for a company."""

    def __init__(
        self,
        domain: str | None = None,
        provider: str = "groq",
    ) -> None:
        self.domain = domain
        self.provider = provider
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.calls: list[dict[str, Any]] = []

    def record(
        self,
        stage: str,
        usage: dict[str, Any],
        model: str | None = None,
        provider: str | None = None,
        domain: str | None = None,
    ) -> None:
        """Record token usage and metadata for a single LLM API call."""
        usage_available = bool(usage.get("usage_available", True))
        prompt = max(0, int(usage.get("prompt_tokens", 0) or 0)) if usage_available else 0
        completion = max(0, int(usage.get("completion_tokens", 0) or 0)) if usage_available else 0
        total = (
            max(0, int(usage.get("total_tokens", prompt + completion) or (prompt + completion)))
            if usage_available
            else 0
        )

        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total

        call_cost = calculate_estimated_cost_usd(
            prompt_tokens=prompt,
            completion_tokens=completion,
            usage_available=usage_available,
        )

        entry: dict[str, Any] = {
            "stage": stage,
            "provider": provider or self.provider,
            "domain": domain if domain is not None else self.domain,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "input_tokens": prompt,
            "output_tokens": completion,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
            "usage_available": usage_available,
            "estimated_cost_usd": call_cost,
        }
        if model:
            entry["model"] = model
        self.calls.append(entry)

    def summary(self) -> dict[str, Any]:
        """Return per-company token usage summary and optional cost estimate."""
        input_rate, output_rate = get_configured_pricing()
        pricing_configured = input_rate is not None and output_rate is not None
        all_available = (
            all(call.get("usage_available", True) for call in self.calls)
            if self.calls
            else True
        )

        estimated_cost = (
            calculate_estimated_cost_usd(
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
                usage_available=True,
            )
            if (pricing_configured and all_available)
            else None
        )

        return {
            # Legacy keys preserved for full backward compatibility.
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": estimated_cost,
            "calls": list(self.calls),
            # Explicit Part A accounting keys.
            "provider": self.provider,
            "domain": self.domain,
            "total_input_tokens": self.prompt_tokens,
            "total_output_tokens": self.completion_tokens,
            "llm_calls": len(self.calls),
            "usage_available": all_available,
            "pricing_configured": pricing_configured,
            "cost_is_estimate": True,
        }


def aggregate_batch_usage(company_results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Aggregate token usage and estimated API costs across multiple company results.

    Returns `estimated_cost_usd=None` whenever pricing is missing or incomplete
    for any counted company with LLM calls so totals are never misleading.
    """
    total_input = 0
    total_output = 0
    total_tokens = 0
    total_calls = 0
    companies_with_usage = 0
    all_usage_available = True
    cost_complete = True
    total_cost = 0.0

    for result in company_results:
        if not isinstance(result, dict):
            continue
        usage = result.get("usage")
        if not isinstance(usage, dict):
            continue

        companies_with_usage += 1
        inp = int(usage.get("total_input_tokens", usage.get("prompt_tokens", 0)) or 0)
        out = int(usage.get("total_output_tokens", usage.get("completion_tokens", 0)) or 0)
        tot = int(usage.get("total_tokens", inp + out) or (inp + out))
        calls = int(usage.get("llm_calls", len(usage.get("calls") or [])) or 0)
        avail = bool(usage.get("usage_available", True))
        cost = usage.get("estimated_cost_usd")

        total_input += inp
        total_output += out
        total_tokens += tot
        total_calls += calls

        if not avail:
            all_usage_available = False

        if calls > 0 or tot > 0:
            if cost is None:
                cost_complete = False
            else:
                total_cost += float(cost)

    final_cost = (
        round(total_cost, 8)
        if (cost_complete and all_usage_available and companies_with_usage > 0 and total_calls > 0)
        else None
    )

    # Zero calls across processed companies with configured pricing cleanly yields 0.0.
    input_rate, output_rate = get_configured_pricing()
    if (
        final_cost is None
        and cost_complete
        and all_usage_available
        and total_calls == 0
        and input_rate is not None
        and output_rate is not None
    ):
        final_cost = 0.0

    return {
        "companies_processed": len(company_results),
        "total_llm_calls": total_calls,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_tokens": total_tokens,
        "estimated_cost_usd": final_cost,
        "usage_available": all_usage_available,
        "cost_is_estimate": True,
    }
