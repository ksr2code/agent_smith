"""Add a no-op ResourceTracker.__del__ when multiprocess lacks one."""

import contextlib
import importlib
from types import ModuleType

module: ModuleType | None = None
with contextlib.suppress(Exception):
    module = importlib.import_module("multiprocess.resource_tracker")
if module is not None:
    tracker = getattr(module, "ResourceTracker", None)
    if tracker is not None and not hasattr(tracker, "__del__"):

        def _noop(self: object) -> None:
            return None

        tracker.__del__ = _noop
