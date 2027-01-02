# Worker checks for T06 and T07

Tested on 2026-12-31 against `0980742` with the default Worker policy.
No production code changed. The Linux tests used the Python 3.10
Bookworm image from the Makefile.

| Environment | Worker and process suite | Separate compatibility suite |
|---|---|---|
| macOS, Python 3.10.21 | 327 passed, 3 Linux-only skips | 21 passed |
| Linux arm64, Python 3.10.19 | 330 passed | 21 passed |

The three skips cover address-space limits and Linux process information.
All three passed on Linux, including recovery after a memory error.
The 330 cases include the nine focused checks below.

## T06 follow-up

The same nine cases in `tests/test_worker_security.py` passed on macOS
and Linux. Each denied request returned an error to the parent with
the reason `PermissionError: attribute access denied`. Five cases also
explicitly assert that the parent received empty stdout. The control
requests below ran separately.

| Cases | What the tests established | Where the evidence stops |
|---|---|---|
| `test_worker_hides_exception_traceback`, `test_worker_hides_nested_traceback_line` | The Worker rejected the restricted attribute reads. The parent received no traceback data. | The source check runs before execution. These examples do not exercise a live frame. |
| `test_nested_frame_field_denied` (two parameters) | Both field names were rejected on a simulated frame. | This checks the names only. It does not retrieve a real frame's globals or builtins. |
| `test_forward_ref_denied_before_outside_read` | The direct control started and hit the directory restriction. The indirect request stopped at the attribute restriction before the marker ran. The file contents stayed unchanged and did not appear in the error. | The indirect request never reached file I/O. |
| `test_module_proxy_blocks_code_type_call`, `test_module_proxy_blocks_function_type_call`, `test_module_proxy_blocks_copied_code_call`, `test_module_proxy_blocks_copied_function_call` | The control import succeeded. The four follow-up operations were denied. | These cases did not establish a file read via a constructed function. They use no outside file. |

In a separate run on each platform, a temporary test wrapper recorded
the status, stdout length and final error line returned by
`SandboxProcess.execute()`. The wrapper did not change the replies. The tests do not establish that later checks ran after an
earlier denial. Keep those limits visible in the T06 review.

## T07 compatibility

`tests/test_worker_compatibility.py` uses one fresh Worker per case.
It runs the supplied code, test imports and every listed check in order.
The test requires successful completion and a final marker. No MCP tools
are registered. The data stays local and is never sent to a model.

| Input | Task IDs | Checks | macOS | Linux |
|---|---|---:|---|---|
| Fewshot | 2, 3, 4, 6, 7, 8, 9 | 25 | 7 passed | 7 passed |
| Train | 602–608, 610–612, 614–616 | 39 | 13 passed | 13 passed |
| Python sequence | Class construction, class name, length, iteration and indexing | One example | Passed | Passed |

These are compatibility checks only. They do not measure agent accuracy.
The import policy in [ADR-0005](adr/0005-import-policy.md) still needs
the architect's decision.

## Reproduce

Run from the repository root with a local copy of the example grader.
Only the compatibility suite needs the grader. Both commands below use the
same seven test files for the 330-case suite.

```sh
tests="tests/test_worker_security.py tests/test_worker_attributes.py tests/test_worker_imports.py tests/test_worker_execution.py tests/test_worker_restrictions.py tests/test_sandbox_config.py tests/test_sandbox_process.py"
make sandbox-tests TESTS="$tests -ra"
make sandbox-tests-linux TESTS="$tests -ra"
export MOULINETTE_DIR=/absolute/path/to/moulinette
T07_MBPP_TESTS=1 uv run pytest -q tests/test_worker_compatibility.py
docker run --rm -v "$PWD:/repo:ro" -w /repo \
  -v "$MOULINETTE_DIR:/moulinette:ro" -e MOULINETTE_DIR=/moulinette \
  -e UV_PROJECT_ENVIRONMENT=/opt/venv -e T07_MBPP_TESTS=1 \
  -e PYTHONDONTWRITEBYTECODE=1 ghcr.io/astral-sh/uv:python3.10-bookworm \
  uv run --frozen python -m pytest -p no:cacheprovider -q tests/test_worker_compatibility.py
```
