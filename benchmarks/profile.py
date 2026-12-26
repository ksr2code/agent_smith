"""The generic bench profile: one BenchProfile per benchmark module."""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from argparse import ArgumentParser, Namespace, _SubParsersAction

    from benchmarks.outcomes import RunFacts
    from benchmarks.records import RunKey, RunRecord
    from benchmarks.runner import BenchConfig, RunContext


def no_retry(ctx: RunContext, facts: RunFacts) -> bool:
    """The default retry hook: never run a second attempt."""
    return False


def no_verbs(sub: _SubParsersAction) -> None:
    """The default verb hook: register no extra CLI verbs."""
    return


@dataclasses.dataclass
class BenchProfile:
    """Everything one benchmark contributes to the shared bench core."""

    name: str
    agent_module: str
    cli_description: str
    run_help: str
    artifacts_dir_name: str
    devlog_file_name: str
    devlog_title: str
    devlog_columns: tuple[str, ...]
    devlog_row: Callable[[RunRecord], str]
    targets: tuple[float, float]
    final_check_section: Callable[[dict], str]
    dataset_digest: Callable[[Path], str]
    select: Callable[[Namespace, Path], list[RunKey]]
    agent_argv: Callable[[BenchConfig, Path, Path, Path], list[str]]
    build_facts: Callable[[RunContext], RunFacts]
    add_arguments: Callable[[ArgumentParser], None]
    preflight_checks: Callable[[Namespace], list[tuple[bool, str]]]
    max_attempts: int = 1
    retry: Callable[[RunContext, RunFacts], bool] = no_retry
    phases: Mapping[str, int] | None = None
    dirty_refusal_splits: tuple[str, ...] = ("test",)
    add_verbs: Callable[[_SubParsersAction], None] = no_verbs


def profile_for(name: str) -> BenchProfile:
    """The profile of benchmarks.<name>, imported by name. Plug-in point."""
    module = importlib.import_module(f"benchmarks.{name}")
    profile: BenchProfile = module.PROFILE
    return profile
