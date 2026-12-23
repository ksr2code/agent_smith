"""Root modules and packages must import from the repository files,
never from shadowed copies in site-packages. If this fails, run:
uv sync --reinstall-package agent-smith (after checking pyproject).
"""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_ROOT = REPO_ROOT / ".venv"
ROOT_MODULES = [
    "models",
    "solution_io",
    "mcp_tools_swebench",
    "mcp_tools_mbpp",
    "agent_mbpp",
]
PACKAGES = ["sandbox", "agent", "llm", "mcp_client", "benchmarks"]


@pytest.mark.parametrize("name", ROOT_MODULES + PACKAGES)
def test_import_resolves_inside_repository(name: str) -> None:
    # Catches: a shadowed site-packages copy masking the source edits.
    module = __import__(name)
    module_file = getattr(module, "__file__", None)
    assert module_file is not None, f"{name} has no source file"
    resolved = Path(module_file).resolve()
    in_repo = REPO_ROOT in resolved.parents
    in_venv = VENV_ROOT in resolved.parents
    assert in_repo and not in_venv, (
        f"{name} resolves to {resolved} — a shadowed copy is masking "
        "your edits. Fix with: uv sync --reinstall-package agent-smith"
    )
