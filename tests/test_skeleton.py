"""Smoke tests for the T01 skeleton (packages + sandbox template).

pytest exits 5 on zero tests; the baseline must stay green.
"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = REPO_ROOT / "sandbox_template.json"

# The subject's exact allowlist: its 20 defaults plus _strptime and time.
EXPECTED_IMPORTS = {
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
    "_strptime",
    "time",
}


def test_sandbox_package_imports() -> None:
    import sandbox

    assert sandbox.__doc__


def test_agent_package_imports() -> None:
    import agent

    assert agent.__doc__


def test_llm_package_imports() -> None:
    import llm

    assert llm.__doc__


def test_mcp_client_package_imports() -> None:
    import mcp_client

    assert mcp_client.__doc__


def test_sandbox_template_matches_subject_defaults() -> None:
    """The template is the subject's default SandboxConfig as data."""
    assert TEMPLATE_PATH.is_file()
    data = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    assert set(data) == {
        "authorized_imports",
        "allowed_directories",
        "max_execution_time_seconds",
        "max_memory_mb",
    }
    # Exact membership + no duplicates: a bare count would pass for
    # any 21 strings.
    imports = data["authorized_imports"]
    assert set(imports) == EXPECTED_IMPORTS
    assert len(imports) == len(set(imports))
    assert data["allowed_directories"] == ["/testbed", "/tmp/agent"]
    # Ints, not floats: JSON 30.0 == 30 is True, but the model later
    # wants int fields.
    assert isinstance(data["max_execution_time_seconds"], int)
    assert isinstance(data["max_memory_mb"], int)
    assert data["max_execution_time_seconds"] == 30
    assert data["max_memory_mb"] == 512
