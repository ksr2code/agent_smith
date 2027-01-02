"""The tests run Worker attribute and format checks in the test process.
T07 L370-386 | docs/planning/IMPLEMENTATION_PLAN.md
"""

from types import CodeType, ModuleType, SimpleNamespace

import pytest

from sandbox.attributes import (
    _sbx_attr,
    checked_delattr,
    checked_getattr,
    checked_hasattr,
    checked_setattr,
    compile_checked,
)
from sandbox.module_proxy import SafeModuleProxy
from sandbox.security import FRAME_PREFIXES


def _run(code: CodeType, scope: dict[str, object]) -> None:
    # Run the code examples written in this test file.
    # Ruff's S102 rule flags exec, which this test helper uses on purpose.
    exec(code, scope)  # noqa: S102


def _scope() -> dict[str, object]:
    return {
        "__name__": "sample",
        "_sbx_attr": _sbx_attr,
        "getattr": checked_getattr,
        "hasattr": checked_hasattr,
        "setattr": checked_setattr,
        "delattr": checked_delattr,
        # Give the test object attributes without defining a class.
        "item": SimpleNamespace(count=7, _count=3),
    }


def test_normal_class_and_private_fields() -> None:
    # This example creates its own object, thing. Other tests use scope's item.
    scope = _scope()
    code = compile_checked("""
class Item:
    def __init__(self):
        self._count = 7

    def format(self):
        return self._count

thing = Item()
result = (__name__, thing.__class__.__name__, thing.format(), thing._count)
""")
    _run(code, scope)
    assert scope["result"] == ("sample", "Item", 7, 7)


# T07 static scan (docs/planning/IMPLEMENTATION_PLAN.md:366).
@pytest.mark.parametrize(
    "source",
    [
        # Restricted attribute reads and double-underscore name access.
        "item.__dict__",
        "__builtins__",
        "__package__ = 'sample'",
        # Double-underscore attribute writes, deletes, and name bindings.
        "item.__doc__ = 'new'",
        "del item.__name__",
        "__name__ = 'new'",
        # The format rewrite uses _sbx_attr, so user code cannot bind it.
        "_sbx_attr = None",
        "def run(_sbx_attr): pass",
        # Check import aliases and each attribute in a chain.
        "import math as __hidden__",
        "item.__class__.__dict__",
    ],
)
def test_static_denial_before_execution(source: str) -> None:
    with pytest.raises(PermissionError, match="attribute access denied"):
        compile_checked(source)


def test_direct_import_name_is_denied_during_scan() -> None:
    # T07 (docs/planning/IMPLEMENTATION_PLAN.md:370) rejects direct
    # double-underscore name reads. _scan reports this one as ImportError.
    with pytest.raises(ImportError, match="direct __import__ access denied"):
        compile_checked("__import__")


@pytest.mark.parametrize("prefix", FRAME_PREFIXES)
def test_reserved_prefix_at_scan_and_runtime(prefix: str) -> None:
    # ❌ The same real field is denied at both stages.
    name = prefix + "sample"
    item = SimpleNamespace(public=7)
    setattr(item, name, 3)
    assert getattr(item, name) == 3
    assert checked_getattr(item, "public") == 7
    with pytest.raises(PermissionError, match="attribute access denied"):
        compile_checked(f"item.{name}")
    scope = _scope()
    scope.update(item=item, prefix=prefix)
    code = compile_checked("getattr(item, prefix + 'sample')")
    with pytest.raises(PermissionError, match="attribute access denied"):
        _run(code, scope)


def test_runtime_operations_and_missing_attribute() -> None:
    item = SimpleNamespace()
    checked_setattr(item, "count", 7)
    assert checked_hasattr(item, "count")
    assert checked_getattr(item, "count", 0) == 7
    assert checked_getattr(item, "__class__") is SimpleNamespace
    checked_delattr(item, "count")
    assert not checked_hasattr(item, "count")
    assert checked_getattr(item, "count", 0) == 0
    with pytest.raises(AttributeError):
        checked_getattr(item, "count")


@pytest.mark.parametrize(
    "operation",
    [
        "getattr(item, name)",
        "getattr(item, name, None)",
        "hasattr(item, name)",
        "setattr(item, name, 0)",
        "delattr(item, name)",
    ],
)
def test_restricted_attribute_never_uses_fallback(operation: str) -> None:
    scope = _scope()
    code = compile_checked("name = '__di' + 'ct__'\n" + operation)
    # Expect PermissionError even when getattr has a default of None.
    with pytest.raises(PermissionError, match="attribute access denied"):
        _run(code, scope)


@pytest.mark.parametrize("wrap", [False, True])
def test_module_checks_apply_to_runtime_access(wrap: bool) -> None:
    module = ModuleType("sample")
    module.count = 7
    module.alias = ModuleType("sys")
    target = SafeModuleProxy(module) if wrap else module
    assert checked_getattr(target, "count") == 7
    with pytest.raises(PermissionError):
        # Reading alias fails because it points to the restricted sys module.
        checked_getattr(target, "alias", None)
    with pytest.raises(PermissionError):
        checked_setattr(target, "count", 0)
    with pytest.raises(PermissionError):
        checked_delattr(target, "count")


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ('"{} {}".format(1, 2)', "1 2"),
        ('"{item.count}".format_map({"item": item})', "7"),
        ('str.format("{}", 1)', "1"),
        ('type("").format("{0:{1.count}}", 1, item)', "      1"),
        ('"{0[_key]}".format({"_key": 7})', "7"),
        ('"{{0._count}}".format()', "{0._count}"),
        ('f"{item._count}"', "3"),
    ],
)
def test_normal_formatting(expression: str, expected: str) -> None:
    scope = _scope()
    code = compile_checked("result = " + expression)
    _run(code, scope)
    assert scope["result"] == expected


@pytest.mark.parametrize(
    "source",
    [
        'render = "{0._count}".format\nrender(item)',
        'str.format("{0._count}", item)',
        'type("").format("{0._count}", item)',
        'getattr("{0._count}", "for" + "mat")(item)',
        '"{item._count}".format_map({"item": item})',
        'str.format_map("{item._count}", {"item": item})',
        '"{0:{1._count}}".format(1, item)',
        '"{0.__class__.__name__}".format(item)',
        '"{0:{1.__name__}}".format(1, str)',
    ],
)
def test_template_denial_at_call_time(source: str) -> None:
    scope = _scope()
    code = compile_checked(source)
    with pytest.raises(PermissionError, match="attribute access denied"):
        _run(code, scope)


def test_saved_method_checks_each_template() -> None:
    scope = _scope()
    # method => render = str.format
    code = compile_checked('render = str.format\nresult = render("{}", 7)')
    _run(code, scope)
    assert scope["result"] == "7"

    code = compile_checked('render("{0._count}", item)')
    with pytest.raises(PermissionError, match="attribute access denied"):
        _run(code, scope)
