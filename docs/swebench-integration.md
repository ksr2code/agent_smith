# SWE-bench integration probes

`tests/test_swebench_integration.py` is the SWE-bench harness's
opt-in readiness suite. It never runs by default: without
`AGENT_SMITH_INTEGRATION=1` the whole module skips, so ordinary test
runs stay daemon-free and network-free.

## What the suite proves

1. The SWE preflight passes end to end against the real grader:
   grader dir, daemon ping, one pool dump, model keys, agent CLI
   (its `--help` must list `--docker`), git state, budgets, the
   image-name cross-check and the grader check. The exit-0 assert
   needs a provider key env var for the probe model and the agent
   CLI module present on the branch under test.
2. The missing-image probe: over an absent image, the grader rejects
   a patch-shaped solution with its `Error validating solution:`
   line — the text the harness maps to `infra` — and pulls no image.
   This probe makes no model call and downloads nothing.
3. The cold-start probe: one docker-mode CLI run over a pool task
   records a run whose outcome shows a working docker-mode pipeline.
   The `run` verb itself performs no harness disk check and no
   harness pull: a cold image is recorded (`image_cached` false) and
   the agent's own missing-image pull downloads it; the 5 GB per
   image check and the harness pull belong to `warm`.

## How to run it

From the repository root, with the project venv's python as `$PY`:

    AGENT_SMITH_INTEGRATION=1 flock -w 1800 /tmp/agent-smith-pytest.lock \
        env LC_ALL=C MOULINETTE_DIR=/path/to/moulinette \
        PYTHONDONTWRITEBYTECODE=1 \
        $PY -m pytest -q -p no:cacheprovider \
        tests/test_swebench_integration.py -rs

`MOULINETTE_DIR` must point at the real grader directory. Without
the environment variable the module reports one skip
(`opt-in: set AGENT_SMITH_INTEGRATION=1`) and pytest exits 5 (no
tests collected) — the expected shape of an ordinary run.

## Prerequisites

- Rootless Docker is THE target: evaluation runs on 42 Ubuntu
  machines with rootless Docker, reached only through the Docker
  Python SDK (`docker.from_env()`, called inside the grader's
  environment); `DOCKER_HOST` is respected as given. On a
  development machine a podman socket works through `DOCKER_HOST`.
- A daemon that answers the SDK ping; without one the module skips,
  naming the failed ping.
- The grader directory reachable through `MOULINETTE_DIR`; without
  it the module skips, naming the missing directory.
- A provider key for the probe model `gpt-oss-120b`; the preflight's
  exit-0 assert needs one set. `models.json` resolves it through the
  `groq` provider, whose `keys_env` are `GROQ_API_KEY` and
  `GROQ_API_KEY_2`.
- Before a cold `run`, ensure free disk space or `warm` the images
  first; `warm` refuses when fewer than 5 GB per image to pull are
  free.

## The cold-start gate

The cold-start probe needs the agent's Docker-mode environment
module (`docker_env`) importable — the T22 gate; until then it skips
with that reason.

## Readiness evidence

The suite passing on real rootless Docker on Ubuntu, as at 42, is
required before evaluation readiness. It has not run yet.
