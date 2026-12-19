"""Import checks for the restricted worker
(the subprocess that runs user code under sandbox rules).
"""

import builtins
import sys
from collections.abc import Iterable, Sequence
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType

from sandbox.module_proxy import SafeModuleProxy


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
