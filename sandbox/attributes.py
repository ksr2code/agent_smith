"""T07 attribute checks for worker code, including string templates.
T07 L370-386 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import _string  # type: ignore[import-not-found]
import ast
from string import Formatter
from types import CodeType, ModuleType
from typing import Any

from sandbox.module_proxy import SafeModuleProxy
from sandbox.security import DUNDER_ALLOWLIST, FORMAT_NAMES, FRAME_PREFIXES

_DENIED = "attribute access denied"


# --- 1. Before execution - scan, rewrite, and compile --------------------
# The rewrite adds _sbx_attr calls that run later with the user code.


def compile_checked(source: str) -> CodeType:
    """The Worker checks and rewrites user code before compiling it."""
    tree = ast.parse(source, filename="<sandbox>")
    # Check the original tree before inserting calls to the worker helper.
    _scan(tree)
    # Replace reads of .format and .format_map with calls to _sbx_attr.
    # For example, "{}".format becomes _sbx_attr("{}", "format").
    rewritten = _FormatReads().visit(tree)
    # Fill in missing line and column numbers on the new nodes.
    # Compile the tree into a code object for exec to run later.
    return compile(ast.fix_missing_locations(rewritten), "<sandbox>", "exec")


def _scan(tree: ast.Module) -> None:
    # Walk the parsed code before it runs and apply the rule for each node.
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            # Block reads of item.f_sample and writes to dunder attributes.
            is_read = isinstance(node.ctx, ast.Load)
            _check_attribute_name(node.attr, write=not is_read)
        elif isinstance(node, ast.Name):
            # Allow reading __name__ and reject direct use of __import__.
            if isinstance(node.ctx, ast.Load):
                if node.id == "__name__":
                    continue
                if node.id == "__import__":
                    raise ImportError("direct __import__ access denied")
            _check_variable_name(node.id)
        # Some syntax stores the bound name directly on its AST node.
        elif isinstance(node, ast.arg):
            # Reject __name__ as a parameter in def run(__name__).
            _check_variable_name(node.arg)
        elif isinstance(node, ast.alias):
            # Reject reserved aliases such as import math as __name__.
            _check_variable_name(node.asname or node.name.split(".")[0])
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            # Check exception aliases and captures like case [first, *__rest].
            _check_variable_name(node.name)
        elif isinstance(node, ast.MatchMapping):
            # Check the bound name __rest in case {"id": item_id, **__rest}.
            _check_variable_name(node.rest)
        elif isinstance(node, ast.MatchClass):
            # Reject the attribute f_sample in case Point(f_sample=0).
            for name in node.kwd_attrs:
                _check_attribute_name(name)
        # Protect the worker helper name and allow def __init__(self).
        elif (
            isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            )
            and node.name == "_sbx_attr"
        ):
            raise PermissionError(_DENIED)


def _check_attribute_name(name: str, *, write: bool = False) -> None:
    # Reject frame-style names like f_sample and unapproved dunder names.
    if name.startswith(FRAME_PREFIXES) or (
        name.startswith("__") and (write or name not in DUNDER_ALLOWLIST)
    ):
        raise PermissionError(_DENIED)


def _check_variable_name(name: str | None) -> None:
    # Check variable names, including parameters and import aliases.
    # Reject assignments such as __name__ = 'sample' or _sbx_attr = None.
    if name and (name.startswith("__") or name == "_sbx_attr"):
        raise PermissionError(_DENIED)


class _FormatReads(ast.NodeTransformer):
    # After the scan passes, replace reads of .format and .format_map.

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        # Visit the object before the dot too. It may contain another read.
        self.generic_visit(node)
        if isinstance(node.ctx, ast.Load) and node.attr in FORMAT_NAMES:
            # Example: render = "{}".format
            # Becomes: render = _sbx_attr("{}", "format")
            # The helper returns a checked string method.
            # Calling render later is when the template gets checked.
            call = ast.Call(
                func=ast.Name(id="_sbx_attr", ctx=ast.Load()),
                args=[node.value, ast.Constant(node.attr)],
                keywords=[],
            )
            # Keep the location of the original read for error reporting.
            return ast.copy_location(call, node)
        # Keep other attribute operations as written.
        return node


# --- 2. During execution - shared attribute checks -----------------------
# Both rewritten code and the helpers below call _sbx_attr at runtime.


def _sbx_attr(obj: object, name: str, *, write: bool = False) -> Any:
    """The Worker checks the requested attribute before accessing it."""
    # obj is the object whose attribute is being accessed.
    # In item.count, obj is the object held by item and name is "count".
    # getattr(item, "count") passes the same object and attribute name.
    if not isinstance(name, str):
        raise TypeError("attribute name must be string")
    _check_attribute_name(name, write=write)
    if write:
        if name.startswith("_") or isinstance(
            obj, (ModuleType, SafeModuleProxy)
        ):
            raise PermissionError(_DENIED)
        return None
    if isinstance(obj, ModuleType):
        obj = SafeModuleProxy(obj)
    value = getattr(obj, name)
    if name in FORMAT_NAMES and (
        isinstance(obj, str)
        or (isinstance(obj, type) and issubclass(obj, str))
    ):
        # value becomes the method argument inside _guard_format.
        return _guard_format(obj, value)
    return value


def _guard_format(obj: object, method: Any) -> Any:
    """The Worker wraps a format method to check each template first."""
    # obj is the value before the dot. method is the value from getattr.

    def guarded(*args: Any, **kwargs: Any) -> str:
        """The wrapper checks the template then calls the original method."""
        # In "{}".format(7), obj is "{}", args is (7,), and kwargs is empty.
        template = obj
        # In str.format("{}", 7), obj is the str class and args[0] is "{}".
        if isinstance(obj, type) and args:
            template = args[0]
        if isinstance(template, str):
            _check_template(template)
        # Call the original method with the same positional and named args.
        return method(*args, **kwargs)

    # Return the wrapper to the Worker code that requested the method.
    return guarded


def _check_template(template: str) -> None:
    """The Worker rejects restricted attribute reads in format templates."""
    # In template "{item.count:>5}", field is "item.count" and spec is ">5".
    for _, field, spec, _ in Formatter().parse(template):
        if field is None:
            continue
        # Check attribute steps like .count and skip bracket lookups.
        _, parts = _string.formatter_field_name_split(field)
        for is_attr, key in parts:
            if is_attr and key.startswith(("_", *FRAME_PREFIXES)):
                raise PermissionError(_DENIED)
        if spec:
            # Format specs can contain nested fields.
            _check_template(spec)


# --- 3. During execution - read, check, set, and delete ------------------
# These four helpers call _sbx_attr before reading or changing attributes.


def checked_getattr(obj: object, name: str, /, *default: object) -> object:
    """The Worker reads the allowed attribute or returns the given default."""
    # checked_getattr(item, "count", 0) uses one optional default.
    if len(default) > 1:
        raise TypeError("getattr expected at most 3 arguments")
    try:
        return _sbx_attr(obj, name)
    except AttributeError:
        if default:
            return default[0]
        raise


def checked_hasattr(obj: object, name: str, /) -> bool:
    """The Worker checks whether the object has the allowed attribute."""
    try:
        _sbx_attr(obj, name)
    except AttributeError:
        return False
    return True


def checked_setattr(obj: object, name: str, value: object, /) -> None:
    """The Worker checks permission then sets the attribute on the object."""
    _sbx_attr(obj, name, write=True)
    setattr(obj, name, value)


def checked_delattr(obj: object, name: str, /) -> None:
    """The Worker checks permission then deletes the object's attribute."""
    _sbx_attr(obj, name, write=True)
    delattr(obj, name)
