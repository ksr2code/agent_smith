"""The tests check the settings the parent loads for the Worker.
T07 L319-327 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import json
from pathlib import Path

import pytest

from sandbox.config import ConfigError, load_config


def test_defaults_match_template() -> None:
    # Check that the default config matches sandbox_template.json.
    template = Path(__file__).resolve().parents[1] / "sandbox_template.json"
    assert load_config(None).model_dump() == json.loads(
        template.read_text(encoding="utf-8")
    )


def test_custom_rules_replace_defaults(tmp_path: Path) -> None:
    # Use file values for fields it sets and defaults for the rest.
    path = tmp_path / "custom.json"
    path.write_text(
        '{"authorized_imports": ["math"], "allowed_directories": [], '
        '"max_memory_mb": 256}',
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.authorized_imports == ["math"]
    assert config.allowed_directories == []
    assert config.max_memory_mb == 256
    assert config.max_execution_time_seconds == 30


def test_empty_import_list_stays_empty(tmp_path: Path) -> None:
    # Keep the import list empty when the file says [].
    path = tmp_path / "none.json"
    path.write_text('{"authorized_imports": []}', encoding="utf-8")
    assert load_config(path).authorized_imports == []
    # For comparison, pass None (no file) to load the defaults.
    assert "math" in load_config(None).authorized_imports


@pytest.mark.parametrize("data", ["{", "[]", '{"authorized_imports": 1}'])
def test_invalid_config_fails(tmp_path: Path, data: str) -> None:
    # Raise ConfigError when the file has invalid settings.
    path = tmp_path / "invalid.json"
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_missing_file_fails(tmp_path: Path) -> None:
    # Raise ConfigError if the requested file does not exist.
    with pytest.raises(ConfigError) as caught:
        load_config(tmp_path / "missing.json")
    # caught: pytest ExceptionInfo object
    # caught.value: ConfigError instance
    # __cause__: exception attribute holding a FileNotFoundError
    assert isinstance(caught.value.__cause__, FileNotFoundError)
