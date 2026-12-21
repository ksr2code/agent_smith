"""Import rules, restricted builtins and resource limits for the worker."""

import builtins
import os
import resource
import sys
from collections.abc import Callable, Iterable, Sequence
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from importlib import import_module
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any, NoReturn

from pydantic import ValidationError

from models import SandboxConfig
from sandbox.attributes import (
    _sbx_attr,
    checked_delattr,
    checked_getattr,
    checked_hasattr,
    checked_setattr,
    compile_checked,
)
from sandbox.module_proxy import SafeModuleProxy
from sandbox.security import REMOVED_BUILTINS
from sandbox.worker_protocol import (
    Execute,
    Init,
    ProtocolError,
    ToolCalls,
    receive,
    send,
)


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

    def _is_module_allowed(self, name: str) -> bool:
        return name in self._exact or name.startswith(self._prefixes)

    def _require_allowed(self, name: str) -> None:
        if not self._is_module_allowed(name):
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
        # fromlist holds the names after import, e.g. ("sqrt",) or ("*",)
        if fromlist and "*" in fromlist:
            raise ImportError("module import denied")
        module = builtins.__import__(name, globals, locals, fromlist, level)
        for item in fromlist or ():
            qualified = f"{name}.{item}"
            if isinstance(sys.modules.get(qualified), ModuleType):
                self._require_allowed(qualified)
        return SafeModuleProxy(module, self._is_module_allowed)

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
        # Load trusted stdlib dependencies before restricting new imports.
        # User imports still go through checked_import, even on cache hits.
        for module in ("heapq", "random", "_strptime"):
            if self._is_module_allowed(module):
                import_module(module)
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


# --- Run one code submission in the worker subprocess -------------------
# Local tests also use _execute through run_code.

OUTPUT_CAP = 10_000


@dataclass
class ExecutionResult:
    status: str
    stdout: str
    error: str | None = None
    final_answer: str | None = None
    exit_code: int | str | None = None


class _Tee:
    """Capture print() output up to OUTPUT_CAP.

    Like Unix tee, keep output for the final result and stream it to the
    parent when a callback is provided.
    """

    def __init__(self, stream: Callable[[str], None] | None) -> None:
        # main() passes a lambda that calls send() for each output chunk.
        self.stream = stream
        self.text = ""
        self.total = 0

    def write(self, text: str) -> int:
        self.total += len(text)
        part = text[: OUTPUT_CAP - len(self.text)]
        if part:
            self.text += part
            if self.stream:
                self.stream(part)
        return len(text)

    def flush(self) -> None:
        """send() already flushes the pipe."""

    def output(self) -> str:
        if self.total <= OUTPUT_CAP:
            return self.text
        # The note itself displaces characters. Include them in the count.
        kept = OUTPUT_CAP
        while True:
            note = f"\n[truncated {self.total - kept} chars]"
            if kept + len(note) == OUTPUT_CAP:
                return self.text[:kept] + note
            kept = OUTPUT_CAP - len(note)


def _execute(
    code: str,
    scope: dict[str, Any],
    stream: Callable[[str], None] | None = None,
) -> ExecutionResult:
    """Run one entry and preserve the caller's variables for the next one."""
    output = _Tee(stream)
    result = ExecutionResult("ok", "")
    # While this code runs, print(7) writes to _Tee.
    with redirect_stdout(output):
        try:
            compiled = compile_checked(code)
            exec(compiled, scope)  # noqa: S102
        except FinalAnswerSignal:
            pass
        except ProtocolError:
            # For example, a reply to tool call 2 arrives while waiting for 1.
            raise
        except KeyboardInterrupt:
            result.status = "keyboard_interrupt"
        except SystemExit as exc:
            result.status = "system_exit"
            result.exit_code = (
                exc.code
                if isinstance(exc.code, (int, str, type(None)))
                else str(exc.code)
            )
        # If the code runs 1 / 0, return the error and accept the next entry.
        except BaseException as exc:  # noqa: BLE001
            result.status = "error"
            result.error = f"{type(exc).__name__}: {exc}"
        finally:
            answer = take_final_answer()
    result.stdout = output.output()
    # An empty string still counts as a submitted answer.
    if answer is not None:
        return ExecutionResult("final", result.stdout, final_answer=answer)
    return result


def run_code(
    code: str, cfg: SandboxConfig, tools: dict[str, Callable[..., Any]]
) -> ExecutionResult:
    """Run a single local example with a fresh scope and supplied tools."""
    scope: dict[str, Any] = {**tools, "__name__": "__main__"}
    install_restrictions(scope, cfg, ImportGate(cfg.authorized_imports))
    result = _execute(code, scope)
    if result.status == "keyboard_interrupt":
        raise KeyboardInterrupt
    if result.status == "system_exit":
        raise SystemExit(result.exit_code)
    return result


# --- Sandbox worker subprocess: receive requests from the parent -------
# --- Execute code and send results back to the parent -------------------


def main() -> None:
    """Read the parent's JSON messages from stdin and send replies to stdout.

    Initialize from the first message and reply with ready. For each exec
    message, reuse the same scope, stream print output, and send the final
    result. Exit the loop when the parent sends shutdown.
    """
    # Check that the first message has the expected init fields and types.
    try:
        init = Init.model_validate(receive())
        cfg = init.settings()
    except ValidationError:
        raise ProtocolError("invalid init message") from None
    apply_resource_limits(cfg)  # Set CPU and supported memory limits.

    # Check allowed import names even when a module is already cached.
    gate = ImportGate(cfg.authorized_imports)
    gate.install_finder()  # Also check new lookups before loading modules.

    # Build functions that forward MCP tool calls to the parent.
    calls = ToolCalls()
    scope: dict[str, Any] = {"__name__": "__main__", **calls.build(init.tools)}
    # Add checked builtins and the internal attribute helper to this scope.
    install_restrictions(scope, cfg, gate)
    send("ready")  # Tell the parent that the worker can accept code.
    while True:
        message = receive()
        if message == {"v": 1, "type": "shutdown"}:
            # Return from main() to exit the worker process.
            return
        try:
            entry = Execute.model_validate(message)
        except ValidationError:
            raise ProtocolError("invalid worker command") from None
        calls.exec_id = entry.exec_id
        apply_resource_limits(cfg)
        result = _execute(
            entry.code,
            scope,
            lambda text: send("stdout", exec_id=calls.exec_id, text=text),
        )
        if calls.failed:
            raise ProtocolError("tool channel failed")
        fields = asdict(result)
        if result.status != "system_exit":
            del fields["exit_code"]
        send("result", exec_id=entry.exec_id, **fields)


if __name__ == "__main__":
    main()
