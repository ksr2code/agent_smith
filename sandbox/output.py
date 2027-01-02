"""Keep worker results and partial output within the same character limit.
T08 L450-453 | docs/planning/IMPLEMENTATION_PLAN.md
"""

OUTPUT_CAP = 10_000
# Far above any legitimate patch, far below the channel's 16 MiB lines.
FINAL_ANSWER_CAP = 1_000_000


def capped_output(text: str, total: int) -> str:
    """The formatter fits the prefix and omitted count within the cap."""
    if total <= OUTPUT_CAP:
        return text
    # The note itself displaces characters. Include them in the count.
    kept = OUTPUT_CAP
    while True:
        note = f"\n[truncated {total - kept} chars]"
        if kept + len(note) == OUTPUT_CAP:
            return text[:kept] + note
        kept = OUTPUT_CAP - len(note)
