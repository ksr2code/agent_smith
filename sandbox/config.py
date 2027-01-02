"""The parent loads the sandbox settings before starting the Worker.
T07 L319-327 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import json
from pathlib import Path

from pydantic import ValidationError

from models import SandboxConfig

# These are the same import rules listed in sandbox_template.json.
# If you change the list here, update the template too.
DEFAULT_IMPORTS = (
    "math",
    "math.*",
    "collections",
    "collections.*",
    "typing",
    "typing.*",
    "functools",
    "operator",
    "itertools",
    "re",
    "json",
    "heapq",
    "bisect",
    "copy",
    "string",
    "random",
    "datetime",
    "datetime.*",
    "array",
    "cmath",
    "_strptime",  # datetime.strptime loads this when parsing a date.
    "time",  # datetime.strftime loads it when formatting a date.
)


class ConfigError(ValueError):
    """The configuration loader reports settings it could not load."""


def load_config(path: Path | None) -> SandboxConfig:
    """The loader fills omitted settings and preserves explicit empty lists."""
    defaults = SandboxConfig(
        authorized_imports=list(DEFAULT_IMPORTS),
        allowed_directories=["/testbed", "/tmp/agent"],
    )
    if path is None:
        return defaults

    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"Cannot read sandbox config: {path}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Invalid JSON in sandbox config: {path}") from exc

    if not isinstance(settings, dict):
        raise ConfigError("Sandbox config must be a JSON object.")

    # model_dump() gives a dict. File settings override its defaults.
    try:
        return SandboxConfig.model_validate(defaults.model_dump() | settings)
    except ValidationError as exc:
        raise ConfigError(f"Invalid sandbox settings: {path}") from exc
