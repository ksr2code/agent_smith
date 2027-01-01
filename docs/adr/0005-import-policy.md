# ADR-0005: Sandbox imports and attribute access

- Status: Proposed
- Review: Both team members, final decision by the architect
- Scope: T06 security tests and T07 worker policy
- Sources: PROJECT_PLAN.md §2, IMPLEMENTATION_PLAN.md T06 and T07

## Context

An allowed module can expose other modules and helpers. Python can also
return cached modules without calling a finder. The worker must check each
request and the attributes it returns. A test must distinguish an actual
policy denial from a missing package or an earlier error.

## Proposed decision

Check the configured exact name or explicit submodule wildcard before
consulting the import cache. Reject relative imports regardless of package
context. Check submodules requested through a from-list independently.
Install the allowlist finder only in the worker after its startup imports.

Keep the default rules in sync with sandbox_template.json. CPython's
datetime.strptime can import _strptime through the caller's import hook.
Allow _strptime for that reason and apply the same proxy checks to it,
including denial of sys. CPython's `datetime.strftime` imports `time`
through the caller's import hook in the same way; allow `time` for that
reason and apply the same proxy checks to it: it offers no Python-level
file, process or network access; its clock setters `clock_settime` and
`clock_settime_ns` are denied by name, so the policy does not depend on
the privilege setting a clock needs; and `time.sleep` is bounded by the
parent's wall clock. Never allowlist modules that provide unrestricted
file access or code execution, including io, codecs, tempfile, pickle and
shelve.

Check module-valued attributes against the same rules using the real
module name, including cached modules and aliases. Hide denied modules
from directory listings. Reject star imports with an import error.
The default rules exclude `__future__`, including its annotations import.
Preload trusted heap, random and date dependencies before installing the
finder. User imports still require an explicit rule.

Allow ordinary single-underscore instance assignments such as `self._x`.
Dynamic attribute writes reject underscore names.

Wrap returned modules recursively. Reject attribute changes and deletion.
Check both direct and runtime attribute access. For string formatting,
check each attribute segment in the actual template, including nested
format specifications. Reject segments starting with an underscore.
Keep re.compile available while removing the builtin compile.

## Security tables

These names follow the T07 implementation plan. Review any change with
the matching worker tests.

### REMOVED_BUILTINS

`breakpoint`, `compile`, `copyright`, `credits`, `eval`, `exec`, `exit`,
`help`, `input`, `license`, `quit`, `vars`, `__loader__`, `__spec__`

### DUNDER_ALLOWLIST

`__bool__`, `__call__`, `__class__`, `__contains__`, `__delitem__`,
`__doc__`, `__enter__`, `__eq__`, `__exit__`, `__float__`, `__ge__`,
`__getitem__`, `__gt__`, `__hash__`, `__index__`, `__init__`, `__int__`,
`__iter__`, `__le__`, `__len__`, `__lt__`, `__module__`, `__name__`,
`__ne__`, `__next__`, `__qualname__`, `__repr__`, `__setitem__`, `__str__`,
`__version__`

### FRAME_PREFIXES

`ag_`, `co_`, `cr_`, `f_`, `gi_`, `tb_`

### FORBIDDEN_ATTRS

`_io`, `builtins`, `codecs`, `contextlib`, `ctypes`, `http`, `importlib`,
`inspect`, `io`, `marshal`, `os`, `pathlib`, `pickle`, `shelve`, `shutil`,
`site`, `socket`, `sre_compile`, `ssl`, `stdlib_re`, `subprocess`, `sys`,
`sysconfig`, `tarfile`, `tempfile`, `types`, `urllib`, `zipfile`

### MODULE_DENIED_EXPORTS

`BuiltinFunctionType`, `CodeType`, `Formatter`, `ForwardRef`, `FrameType`,
`FunctionType`, `LambdaType`, `MethodType`, `ModuleType`, `TracebackType`,
`attrgetter`, `clock_settime`, `clock_settime_ns`, `eval`, `exec`,
`fdopen`, `get_args`, `get_field`, `get_type_hints`, `methodcaller`, `open`,
`open_code`, `vformat`, `singledispatch`, `singledispatchmethod`,
`update_wrapper`, `UserString`, `wraps`

### FORMAT_NAMES

`format`, `format_map`

## Denial exceptions and final error line

For an uncaught policy denial, the worker returns `status="error"` and
the parent preserves the last nonblank line of `ExecutionResult.error`.
Use the following lines for each operation. File denials already use
`PermissionError` under T07. The other choices are proposed here.

| Operation denied | Last nonblank line |
|---|---|
| Relative import, regardless of package context | `ImportError: relative import denied` |
| Other disallowed module or submodule import | `ImportError: module import denied` |
| Restricted attribute read, write or deletion, including template fields | `PermissionError: attribute access denied` |
| File access outside the allowed directories | `PermissionError: allowed directories: (...)` |

A traceback may precede the line. Do not append a hint or a second
message after it. Keep file contents, private values and secrets out of
diagnostics. Use the same attribute denial for static and runtime checks.

Report the operation that actually failed. A denied assignment before an
import does not count as a denied import. Keep ordinary Python errors
unchanged, including a missing parent package, a missing attribute and
a removed builtin's `NameError`. A timeout or worker crash follows the
[execution protocol](../protocol.md) and cannot satisfy a denial test.

T06 checks the final line and rejects unrelated failures. Until both
reviewers agree, keep the import and attribute assertions independent
of a single exception class. After acceptance, check the agreed lines
against the worker results on macOS and Linux.

## Alternatives and consequences

A finder alone misses cached imports. A static scan alone misses names
assembled at runtime. Checking both requires independent tests for each
layer, with positive controls for permitted behavior. Recheck the tables
and record newly discovered exposures during the T26 audit.
