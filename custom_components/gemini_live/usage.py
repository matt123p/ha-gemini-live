"""Normalize optional provider usage. Never infer missing data from audio length."""

from typing import Any

from .live import LiveEvent


def _counts(**values: Any) -> dict[str, int]:
    return {key: n for key, n in values.items() if type(n) is int and n >= 0}


def realtime_usage(response: dict[str, Any]) -> LiveEvent:
    """OpenAI and Qwen use singular and plural detail keys respectively."""
    usage = response["usage"]
    counts = _counts(tokens=usage.get("total_tokens"))
    for side in ("input", "output"):
        details = usage.get(f"{side}_token_details")
        if not isinstance(details, dict) or not details:
            details = usage.get(f"{side}_tokens_details")
        if not isinstance(details, dict):
            details = {}
        counts.update(
            _counts(
                **{
                    side: usage.get(f"{side}_tokens"),
                    f"{side}_text": details.get("text_tokens"),
                    f"{side}_audio": details.get("audio_tokens"),
                }
            )
        )
        if side == "input":
            counts.update(_counts(cached=details.get("cached_tokens")))
    return LiveEvent(usage=counts, usage_id=response.get("id"))


def gemini_usage(metadata: Any) -> LiveEvent:
    """Live usage metadata can be refreshed while a generation is in progress."""
    counts = _counts(
        tokens=getattr(metadata, "total_token_count", None),
        input=getattr(metadata, "prompt_token_count", None),
        output=getattr(metadata, "response_token_count", None),
        cached=getattr(metadata, "cached_content_token_count", None),
        thoughts=getattr(metadata, "thoughts_token_count", None),
    )
    for source, side in (("prompt", "input"), ("response", "output")):
        for part in getattr(metadata, f"{source}_tokens_details", None) or ():
            modality = getattr(part, "modality", None)
            kind = str(getattr(modality, "value", modality)).lower()
            if kind in ("audio", "text"):
                counts.update(
                    _counts(**{f"{side}_{kind}": getattr(part, "token_count", None)})
                )
    return LiveEvent(usage=counts, usage_snapshot=True)


def nova_usage(event: dict[str, Any]) -> LiveEvent:
    """Sum Bedrock's incremental usage, never its session totals."""
    delta = (event.get("details") or {}).get("delta") or {}
    counts = {}
    for side in ("input", "output"):
        details = delta.get(side) or {}
        parts = _counts(
            text=details.get("textTokens"), audio=details.get("speechTokens")
        )
        counts.update({f"{side}_{key}": n for key, n in parts.items()})
        if len(parts) == 2:
            counts[side] = sum(parts.values())
    if "input" in counts and "output" in counts:
        counts["tokens"] = counts["input"] + counts["output"]
    return LiveEvent(usage=counts)
