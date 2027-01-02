"""The tests check which module attributes the proxy lets user code read.
T07 L364-369 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import math
from types import ModuleType

import pytest

from sandbox.module_proxy import SafeModuleProxy
from sandbox.worker import ImportGate


def test_import_proxy_allows_math_reads_and_calls() -> None:
    proxy = ImportGate(["math"]).checked_import("math")
    assert type(proxy) is SafeModuleProxy
    # ✅ constants and public functions
    assert proxy.pi == math.pi
    assert proxy.isqrt(16) == 4


def test_proxy_keeps_re_compile_available() -> None:
    proxy = ImportGate(["re"]).checked_import("re")
    assert proxy.compile("cat").fullmatch("cat") is not None


@pytest.mark.parametrize(
    "name", ["_private", "_module", "f_value", "Formatter"]
)
def test_proxy_denies_restricted_attributes(name: str) -> None:
    module = ModuleType("sample")
    setattr(module, name, 7)  # E.g. module._private = 7.
    proxy = SafeModuleProxy(module)
    # ❌ Read a restricted attribute that exists on the original module.
    with pytest.raises(PermissionError, match="attribute access denied"):
        getattr(proxy, name)
    assert name not in dir(proxy)


def test_proxy_wraps_child_and_blocks_sys_alias() -> None:
    root = ModuleType("sample")
    child = ModuleType("sample.child")
    child.count = 7
    child.alias = ModuleType("sys")
    root.child = child

    proxy = SafeModuleProxy(root)
    assert type(proxy.child) is SafeModuleProxy
    # ✅ child.count | ❌ child.alias: forbidden module (sys)
    assert proxy.child.count == 7
    with pytest.raises(PermissionError, match="attribute access denied"):
        _ = proxy.child.alias
    assert "alias" not in dir(proxy.child)


def test_proxy_rejects_writes_and_deletes() -> None:
    module = ModuleType("sample")
    module.count = 7
    proxy = SafeModuleProxy(module)
    with pytest.raises(PermissionError, match="attribute access denied"):
        proxy.count = 0
    with pytest.raises(PermissionError, match="attribute access denied"):
        delattr(proxy, "count")
    assert module.count == 7


def test_proxy_lists_public_members_and_names_the_module() -> None:
    module = ModuleType("sample")
    module.count = 7
    proxy = SafeModuleProxy(module)
    assert "count" in dir(proxy)
    assert proxy.__name__ == "sample"
    assert repr(proxy) == proxy.__repr__() == "<module proxy 'sample'>"
    with pytest.raises(AttributeError):
        _ = proxy.missing
