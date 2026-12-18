"""API-key ring with round-robin rotation (T15; ADR-0006).

429 -> rotate; a reset reopens rate-limited keys only (auth
rejections are permanent). Repr/str show counts, never key values.
"""

from collections.abc import Sequence


class KeyRing:
    """Round-robin over one provider's keys; rate-limited vs retired sets."""

    def __init__(self, keys: Sequence[str]) -> None:
        self._keys: tuple[str, ...] = tuple(keys)
        self._rate_limited: set[str] = set()
        self._retired: set[str] = set()
        self._position = 0

    def next_key(self) -> str | None:
        """Return the next usable key, or ``None`` if none remains."""
        for offset in range(len(self._keys)):
            index = (self._position + offset) % len(self._keys)
            key = self._keys[index]
            if key not in self._rate_limited and key not in self._retired:
                self._position = (index + 1) % len(self._keys)
                return key
        return None

    def mark_exhausted(self, key: str, *, permanent: bool = False) -> None:
        """Bench ``key``: rate-limited (default) or retired forever."""
        if permanent:
            self._retired.add(key)
        else:
            self._rate_limited.add(key)

    def reset(self) -> None:
        """Reopen rate-limited keys; retired keys stay out."""
        self._rate_limited.clear()

    def __len__(self) -> int:
        return len(self._keys)

    def __repr__(self) -> str:
        exhausted = len(self._rate_limited) + len(self._retired)
        return f"KeyRing({len(self._keys)} keys, {exhausted} exhausted)"

    __str__ = __repr__
