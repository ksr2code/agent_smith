"""The tests check how the Worker handles standard-library imports.
T07 L357-363 | docs/planning/IMPLEMENTATION_PLAN.md
"""

import builtins
import collections.abc
import sys
from pathlib import Path

import pytest

from sandbox.module_proxy import SafeModuleProxy
from sandbox.worker import ImportGate


def test_relative_import_denied_with_known_parent() -> None:
    # Use collections as the parent package for "from . import abc".
    scope = {"__package__": "collections"}
    normal = builtins.__import__("", scope, fromlist=("abc",), level=1)
    assert normal is collections and normal.abc is collections.abc

    # The same request must fail even when the package is allowed.
    gate = ImportGate(["collections", "collections.*"])
    with pytest.raises(ImportError, match="relative import denied"):
        gate.checked_import("", scope, fromlist=("abc",), level=1)


def test_relative_import_denied_without_parent() -> None:
    # "from . import abc" must get a policy denial without a parent.
    gate = ImportGate([])
    with pytest.raises(ImportError, match="relative import denied"):
        gate.checked_import("", fromlist=("abc",), level=1)


def test_direct_import_of_cached_submodule_is_denied() -> None:
    # The import cache holds the same collections.abc module object.
    assert sys.modules["collections.abc"] is collections.abc
    # Deliberately allow only collections, without collections.*.
    gate = ImportGate(["collections"])
    with pytest.raises(ImportError, match="module import denied"):
        gate.checked_import("collections.abc")


def test_from_import_of_cached_submodule_is_denied() -> None:
    # ❌ abc: cached submodule needs its own rule.
    gate = ImportGate(["collections"])
    with pytest.raises(ImportError, match="module import denied"):
        gate.checked_import("collections", fromlist=("abc",))


def test_from_import_accepts_an_ordinary_member() -> None:
    # ✅ deque: class covered by the parent rule.
    gate = ImportGate(["collections"])
    module = gate.checked_import("collections", fromlist=("deque",))
    assert type(module) is SafeModuleProxy
    assert module.deque is collections.deque


def test_wildcard_allows_submodule() -> None:
    # collections.* permits abc through both import forms.
    gate = ImportGate(["collections", "collections.*"])
    parent = gate.checked_import("collections", fromlist=("abc",))
    direct = gate.checked_import("collections.abc")
    assert type(parent.abc) is SafeModuleProxy
    assert parent.abc.__name__ == direct.abc.__name__ == "collections.abc"


@pytest.mark.parametrize("name", ["collections", "collections_other.abc"])
def test_wildcard_requires_a_submodule_of_its_root(name: str) -> None:
    # ✅ collections.abc
    # ❌ collections (parent) vs. ❌ collections_other.abc (other package)
    gate = ImportGate(["collections.*"])
    with pytest.raises(ImportError, match="module import denied"):
        gate.find_spec(name)
    assert gate.find_spec("collections.abc") is None


def test_finder_checks_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # monkeypatch restores Python's search paths and finders after the test.
    # 1. Create a real package and put its folder on Python's search path.
    package = tmp_path / "import_gate_fixture"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "child.py").write_text("value = 7", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    # 2. Allow only the parent and put the gate first in a copied finder list.
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    gate = ImportGate(["import_gate_fixture"])
    gate.install_finder()
    assert sys.meta_path[0] is gate

    # 3. Load the parent and confirm the child is denied before loading.
    try:
        root = gate.checked_import("import_gate_fixture")
        assert root.__name__ == "import_gate_fixture"
        with pytest.raises(ImportError, match="module import denied"):
            gate.checked_import("import_gate_fixture", fromlist=("child",))
        assert "import_gate_fixture.child" not in sys.modules
    finally:
        sys.modules.pop("import_gate_fixture.child", None)
        sys.modules.pop("import_gate_fixture", None)


def test_cached_attribute_requires_submodule_rule() -> None:
    # A cached child must obey the same rules as an explicit import.
    parent = ImportGate(["collections"]).checked_import("collections")
    assert parent.deque is collections.deque
    with pytest.raises(ImportError, match="module import denied"):
        _ = parent.abc
    assert "abc" not in dir(parent)


def test_star_import_denied_as_import() -> None:
    # Reject the star before the proxy is asked for __all__.
    with pytest.raises(ImportError, match="module import denied"):
        ImportGate(["math"]).checked_import("math", fromlist=("*",))
