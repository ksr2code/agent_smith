"""Access rules for code running in the sandbox worker.
T07 L329-354 | docs/planning/IMPLEMENTATION_PLAN.md
"""

from typing import Final

# Rules from docs/planning/IMPLEMENTATION_PLAN.md (T07).

# T07 L327-328 | Remove these built-in functions from the worker.
REMOVED_BUILTINS: Final = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__loader__",
        "__spec__",
        "breakpoint",
        "input",
        "vars",
        "exit",
        "quit",
        "help",
        "license",
        "credits",
        "copyright",
    }
)

# T07 L329-334 | Only these double-underscore attributes are allowed.
DUNDER_ALLOWLIST: Final = frozenset(
    {
        "__init__",
        "__name__",
        "__qualname__",
        "__module__",
        "__class__",
        "__doc__",
        "__version__",
        "__repr__",
        "__str__",
        "__eq__",
        "__ne__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__hash__",
        "__len__",
        "__getitem__",
        "__setitem__",
        "__delitem__",
        "__contains__",
        "__iter__",
        "__next__",
        "__call__",
        "__enter__",
        "__exit__",
        "__bool__",
        "__int__",
        "__float__",
        "__index__",
    }
)

# T07 L335 | Block prefixes used by frames and tracebacks (f_, tb_),
# generators and coroutines (gi_, cr_, ag_), and code objects (co_).
FRAME_PREFIXES: Final = ("f_", "tb_", "gi_", "cr_", "ag_", "co_")

# T07 L336-341 | Block these modules and aliases on allowed modules too.
FORBIDDEN_ATTRS: Final = frozenset(
    {
        "sys",
        "os",
        "subprocess",
        "socket",
        "builtins",
        "importlib",
        "ctypes",
        "pathlib",
        "shutil",
        "codecs",
        "io",
        "_io",
        "tempfile",
        "pickle",
        "shelve",
        "marshal",
        "zipfile",
        "tarfile",
        "ssl",
        "http",
        "urllib",
        "inspect",
        "site",
        "sysconfig",
        "types",
        "sre_compile",
        "stdlib_re",
        "contextlib",
    }
)

# T07 L342-349 | Block these exports by name. Keep re.compile available.
MODULE_DENIED_EXPORTS: Final = frozenset(
    {
        "attrgetter",
        "methodcaller",
        "Formatter",
        "UserString",
        # These wrappers can copy attributes the sandbox forbids reading.
        "update_wrapper",
        "wraps",
        "singledispatch",
        "singledispatchmethod",
        "vformat",
        "get_field",
        "open",
        "fdopen",
        "open_code",
        "CodeType",
        "FunctionType",
        "LambdaType",
        "FrameType",
        "TracebackType",
        "BuiltinFunctionType",
        "MethodType",
        "ModuleType",
        "eval",
        "exec",
        "ForwardRef",
        # get_args can expose a ForwardRef through a typing alias.
        "get_args",
        "get_type_hints",
        # Setting a clock needs a privilege the worker does not have.
        "clock_settime",
        "clock_settime_ns",
    }
)

# T07 L350 | Check these string methods separately when handling templates.
FORMAT_NAMES: Final = frozenset({"format", "format_map"})
