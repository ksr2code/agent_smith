"""The root modules and packages must import FROM the repository.

The editable install must expose root modules through the editable
path entries to the repository files, never as real copies in
site-packages: a shadowed copy makes edits invisible to tests until a
forced re-sync. If this test fails, run:

    uv sync --reinstall-package agent-smith

after checking the pyproject build configuration (see the comment on
[tool.hatch.build.targets.wheel]).
"""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_ROOT = REPO_ROOT / ".venv"
ROOT_MODULES = ["models", "solution_io", "mcp_tools_swebench"]
PACKAGES = ["sandbox", "agent", "llm", "mcp_client"]


@pytest.mark.parametrize("name", ROOT_MODULES + PACKAGES)
def test_import_resolves_inside_repository(name: str) -> None:
    module = __import__(name)
    module_file = getattr(module, "__file__", None)
    assert module_file is not None, f"{name} has no source file"
    resolved = Path(module_file).resolve()
    # The project venv lives INSIDE the repository, so "under the repo
    # root" alone is trivially true for a shadowed site-packages copy:
    # the source must be under the repo root and NOT under the venv.
    in_repo = REPO_ROOT in resolved.parents
    in_venv = VENV_ROOT in resolved.parents
    assert in_repo and not in_venv, (
        f"{name} resolves to {resolved} — a shadowed copy is masking "
        "your edits. Fix with: uv sync --reinstall-package agent-smith"
    )
