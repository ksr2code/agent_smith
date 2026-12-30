"""The SWE-bench bench CLI: preflight, run, report, compare, sync, ledger."""

import sys

from benchmarks import cli
from benchmarks.swebench import SWEBENCH_PROFILE


def main(argv: list[str] | None = None) -> int:
    """Parse argv, dispatch one subcommand, return the exit code."""
    return cli.main(argv, SWEBENCH_PROFILE)


if __name__ == "__main__":
    sys.exit(main())
