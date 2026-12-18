"""Post-hoc usage sanity check against the visible reply (T15).

Reported-vs-implied token divergence catches under-reporting and
hidden reasoning; see ``sanity_check_usage``.
"""

from llm.client import LLMResponse

_DIVERGENCE_RATIO = 5.0


def sanity_check_usage(text: str, usage: LLMResponse) -> str | None:
    """Note when reported output tokens diverge >5x from the reply."""
    output_tokens = usage.output_tokens
    implied = len(text) / 4.0
    if implied == 0.0:
        # Empty reply: any reported token is invisible work (hidden
        # reasoning signature).
        divergent = output_tokens > 0
        ratio_text = "infinite"
    elif output_tokens == 0:
        divergent = True
        ratio_text = "infinite"
    else:
        ratio = max(output_tokens / implied, implied / output_tokens)
        divergent = ratio > _DIVERGENCE_RATIO
        ratio_text = f"{ratio:.1f}"
    if not divergent:
        return None
    return (
        f"usage divergence >5x for '{usage.model_name}': reported "
        f"{output_tokens} output tokens vs ~{int(implied)} implied "
        f"by {len(text)} visible chars (ratio {ratio_text}; hidden "
        f"reasoning or under-reporting) — verify on a real call and "
        f"record in docs/log.md"
    )
