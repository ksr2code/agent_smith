"""Read-only module access for the worker."""

from types import ModuleType

from sandbox.security import (
    DUNDER_ALLOWLIST,
    FORBIDDEN_ATTRS,
    FRAME_PREFIXES,
    MODULE_DENIED_EXPORTS,
)


def _blocked_name(name: str) -> bool:
    return (
        name in FORBIDDEN_ATTRS
        or name in MODULE_DENIED_EXPORTS
        or name.startswith(FRAME_PREFIXES)
        or (name.startswith("_") and name not in DUNDER_ALLOWLIST)
    )


def _blocked_module(value: object) -> bool:
    if isinstance(value, ModuleType):
        # Split the real module name at dots and block any forbidden part.
        return any(
            part in FORBIDDEN_ATTRS for part in value.__name__.split(".")
        )
    return False


class SafeModuleProxy:
    """Expose allowed module members and wrap nested modules."""

    __slots__ = ("_module",)

    def __init__(self, module: ModuleType) -> None:
        # Store the module on the read-only proxy using object's setter.
        object.__setattr__(self, "_module", module)

    def __getattribute__(self, name: str) -> object:
        # Read one attribute's value, e.g. math_proxy.pi gives 3.14...
        if _blocked_name(name):
            raise PermissionError("attribute access denied")
        # Use the proxy's own type and display method.
        if name == "__class__":
            return type(self)
        if name in {"__repr__", "__str__"}:
            return object.__getattribute__(self, "__repr__")
        module = object.__getattribute__(self, "_module")
        value = getattr(module, name)
        # A visible attribute can still point to a blocked module.
        if _blocked_module(value):
            raise PermissionError("attribute access denied")
        if isinstance(value, ModuleType):
            return SafeModuleProxy(value)
        return value

    def __setattr__(self, name: str, value: object) -> None:
        # Reject setting or changing an attribute through the proxy.
        raise PermissionError("attribute access denied")

    def __delattr__(self, name: str) -> None:
        # Reject deleting an attribute through the proxy.
        raise PermissionError("attribute access denied")

    def __dir__(self) -> list[str]:
        # List visible attribute names at this level, e.g. "pi".
        module = object.__getattribute__(self, "_module")
        return sorted(
            name
            for name, value in vars(module).items()
            if not _blocked_name(name) and not _blocked_module(value)
        )

    def __repr__(self) -> str:
        # Show the original module's name as text, e.g. <module proxy 'math'>.
        module = object.__getattribute__(self, "_module")
        return f"<module proxy {module.__name__!r}>"
