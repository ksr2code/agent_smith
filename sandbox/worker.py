"""Import rules, restricted builtins and resource limits for the worker."""

import builtins
import os
import resource
import sys
from collections.abc import Callable, Iterable, Sequence
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any, NoReturn

from models import SandboxConfig
from sandbox.attributes import (
    _sbx_attr,
    checked_delattr,
    checked_getattr,
    checked_hasattr,
    checked_setattr,
)
from sandbox.module_proxy import SafeModuleProxy
from sandbox.security import REMOVED_BUILTINS


# MetaPathFinder is Python's finder interface. Once in sys.meta_path,
# this gate gets a find_spec() call whenever Python asks it to find a module.
class ImportGate(MetaPathFinder):
    """Check user imports and module loads in the worker."""

    def __init__(self, authorized_imports: Iterable[str]) -> None:
        rules = frozenset(authorized_imports)
        self._exact = frozenset(
            rule for rule in rules if not rule.endswith(".*")
        )
        self._prefixes = tuple(
            rule[:-1] for rule in rules if rule.endswith(".*")
        )

    def _require_allowed(self, name: str) -> None:
        if name not in self._exact and not name.startswith(self._prefixes):
            raise ImportError("module import denied")

    def checked_import(
        self,
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: Sequence[str] | None = (),
        level: int = 0,
    ) -> SafeModuleProxy:
        """Check the request before Python can return a cached module."""
        if level != 0:
            raise ImportError("relative import denied")
        self._require_allowed(name)
        module = builtins.__import__(name, globals, locals, fromlist, level)
        for item in fromlist or ():
            members = (
                getattr(module, "__all__", ()) if item == "*" else (item,)
            )
            for member in members:
                qualified = f"{name}.{member}"
                if isinstance(sys.modules.get(qualified), ModuleType):
                    self._require_allowed(qualified)
        return SafeModuleProxy(module)

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        # checked_import: all imports (cache too) vs. find_spec: new lookups
        self._require_allowed(fullname)
        return None

    def install_finder(self) -> None:
        """Install after the worker finishes its own startup imports."""
        sys.meta_path.insert(0, self)


# --- File access --------------------------------------------------------


def make_checked_open(directories: Iterable[str]) -> Callable[..., Any]:
    """Resolve allowed directories once and check each file before opening."""
    # 1. Save allowed directories as a tuple of absolute paths.
    # realpath follows symlinks.
    roots = tuple(os.path.realpath(path) for path in directories if path)

    def checked_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        # 2. Require one file path. An integer refers to an open file.
        # args[6] is the seventh argument after file, the optional opener.
        # None uses the default. A custom opener controls what gets opened.
        if (
            isinstance(file, int)
            or (len(args) > 6 and args[6] is not None)
            or kwargs.get("opener") is not None
        ):
            raise PermissionError("expected a path and the default opener")
        # 3. fsdecode turns the input into path text. realpath resolves it.
        path = os.path.realpath(os.fsdecode(file))
        # The shared path must equal an allowed root, such as /work
        # for /work/note.txt.
        if not any(os.path.commonpath((root, path)) == root for root in roots):
            raise PermissionError(f"allowed directories: {roots}")
        # 4. Open the checked path and return the file object.
        return builtins.open(path, *args, **kwargs)

    return checked_open


# --- Final answer -------------------------------------------------------

_answer: str | None = None


class FinalAnswerSignal(BaseException):
    """Stop the current execution after saving its answer."""


def final_answer(answer: str) -> NoReturn:
    """Keep the first answer even if user code catches the signal."""
    global _answer
    if _answer is None:
        _answer = str(answer)
    raise FinalAnswerSignal()


def take_final_answer() -> str | None:
    """Collect the answer and clear the slot for the next execution."""
    global _answer
    answer = _answer
    _answer = None
    return answer


# --- Execution environment ----------------------------------------------


def install_restrictions(
    scope: dict[str, Any], config: SandboxConfig, gate: ImportGate
) -> None:
    """Give user code its own builtins without changing Python's originals."""
    allowed = vars(builtins).copy()
    for name in REMOVED_BUILTINS:
        allowed.pop(name, None)
    allowed.update(
        __import__=gate.checked_import,
        open=make_checked_open(config.allowed_directories),
        getattr=checked_getattr,
        hasattr=checked_hasattr,
        setattr=checked_setattr,
        delattr=checked_delattr,
        final_answer=final_answer,
    )
    scope["__builtins__"] = allowed
    scope["_sbx_attr"] = _sbx_attr


# --- Worker process limits ----------------------------------------------


def _set_limit(kind: int, requested: int) -> None:
    """Set the active limit for a resource such as CPU time or memory."""
    # kind selects the resource. getrlimit returns (soft, hard).
    # Soft is the active limit. Hard is the highest soft limit we can set.
    _, hard = resource.getrlimit(kind)
    if hard != resource.RLIM_INFINITY:
        requested = min(requested, hard)
    # Set the new soft limit and keep the existing hard limit.
    resource.setrlimit(kind, (requested, hard))


def apply_resource_limits(config: SandboxConfig) -> None:
    """Apply process limits only inside the worker subprocess."""
    # macOS exposes RLIMIT_AS but does not enforce it reliably.
    if sys.platform != "darwin" and hasattr(resource, "RLIMIT_AS"):
        _set_limit(resource.RLIMIT_AS, config.max_memory_mb * 1024 * 1024)
    # The parent handles wall time. CPU time accumulates across executions.
    usage = resource.getrusage(resource.RUSAGE_SELF)
    used = int(usage.ru_utime + usage.ru_stime)
    _set_limit(
        resource.RLIMIT_CPU, used + config.max_execution_time_seconds + 60
    )
