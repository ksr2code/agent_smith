"""Import rules, restricted builtins and resource limits for the worker.
T07 L357-363, L387-403 | docs/planning/IMPLEMENTATION_PLAN.md
"""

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
from sandbox.output import FINAL_ANSWER_CAP, OUTPUT_CAP, capped_output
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
    """The Worker uses this gate to check imports requested by user code."""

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
        """The Worker checks the requested module, including cached modules."""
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
        """The Worker finishes startup imports before installing its finder."""
        # Load trusted stdlib dependencies before restricting new imports.
        # User imports still go through checked_import, even on cache hits.
        for module in ("heapq", "random", "_strptime"):
            if self._is_module_allowed(module):
                import_module(module)
        sys.meta_path.insert(0, self)


# --- File access --------------------------------------------------------


def make_checked_open(directories: Iterable[str]) -> Callable[..., Any]:
    """The Worker resolves allowed directories and checks each file path."""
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
    """The Worker raises this signal after storing the submitted answer."""


def final_answer(answer: str) -> NoReturn:
    """The Worker keeps the first answer if user code catches the signal."""
    global _answer
    text = str(answer)
    if len(text) > FINAL_ANSWER_CAP:
        raise ValueError(
            f"final answer too large: {len(text)} characters "
            f"(limit {FINAL_ANSWER_CAP})"
        )
    if _answer is None:
        _answer = text
    raise FinalAnswerSignal()


def take_final_answer() -> str | None:
    """The Worker reads the saved answer and clears it for the next run."""
    global _answer
    answer = _answer
    _answer = None
    return answer


# --- Execution environment ----------------------------------------------


def install_restrictions(
    scope: dict[str, Any], config: SandboxConfig, gate: ImportGate
) -> None:
    """The Worker gives user code a restricted copy of Python's builtins."""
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
    """The Worker sets its active limit for CPU time or memory."""
    # kind selects the resource. getrlimit returns (soft, hard).
    # Soft is the active limit. Hard is the highest soft limit we can set.
    _, hard = resource.getrlimit(kind)
    if hard != resource.RLIM_INFINITY:
        requested = min(requested, hard)
    # Set the new soft limit and keep the existing hard limit.
    resource.setrlimit(kind, (requested, hard))


def apply_resource_limits(config: SandboxConfig) -> None:
    """The Worker applies CPU and memory limits to its own process."""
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


@dataclass
class ExecutionResult:
    status: str
    stdout: str
    error: str | None = None
    final_answer: str | None = None
    exit_code: int | str | None = None


class _Tee:
    """The Worker captures prints and can stream them to the parent."""

    def __init__(self, stream: Callable[[str], None] | None) -> None:
        # main() defines stream in sandbox/worker.py:347 as the lambda
        # passed to _execute(). It sends the Worker's stdout to the parent.
        self.stream = stream
        self.text = ""
        self.total = 0

    def write(self, text: str) -> int:
        self.total += len(text)
        self.text += text[: OUTPUT_CAP - len(self.text)]
        # The parent also needs the full count if no result ever arrives.
        # Stream bounded chunks, but keep only the prefix in this process.
        if self.stream:
            for start in range(0, len(text), OUTPUT_CAP):
                self.stream(text[start : start + OUTPUT_CAP])
        return len(text)

    def flush(self) -> None:
        """The Worker's send() flushes each message it sends to the parent."""

    def output(self) -> str:
        return capped_output(self.text, self.total)


def _execute(
    code: str,
    scope: dict[str, Any],
    stream: Callable[[str], None] | None = None,
) -> ExecutionResult:
    """The sandbox runs user code in the supplied Python scope."""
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
            raw = exc.code
            if isinstance(raw, bool):
                raw = int(raw)
            # Keep the reported code small: cap text, describe huge ints.
            if isinstance(raw, str):
                result.exit_code = capped_output(raw, len(raw))
            elif (
                isinstance(raw, int)
                and not isinstance(raw, bool)
                and not -(2**63) <= raw < 2**64
            ):
                result.exit_code = f"<exit code with {raw.bit_length()} bits>"
            elif isinstance(raw, (int, str, type(None))):
                result.exit_code = raw
            else:
                text = str(raw)
                result.exit_code = capped_output(text, len(text))
        # If the code runs 1 / 0, return the error and accept the next entry.
        except BaseException as exc:  # noqa: BLE001
            result.status = "error"
            text = f"{type(exc).__name__}: {exc}"
            result.error = capped_output(text, len(text))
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
    """Tests run Python code in their own process with a fresh scope."""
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
    """The Worker reads parent requests from stdin and replies on stdout.

    The Worker applies the parent's settings and sends ready. For each
    exec request, the Worker reuses the scope and sends the parent the
    print output and execution result. The parent ends the loop by
    sending shutdown.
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
