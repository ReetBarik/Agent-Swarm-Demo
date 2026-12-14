# Agent-Swarm-Demo

Coordinating swarms of LLM agents on Aurora, built on
[Ensemble Launcher](https://github.com/argonne-lcf/ensemble_launcher) (EL).

**Status:** step 1, reproducing the batched and request-driven vLLM inference examples from
ALCF's GettingStarted repo on a pinned EL. Verified on 2 Aurora nodes (2026-12-14): the
request-driven example ran with Llama-3.1-8B (24 engines, 768/768 requests) and Llama-3.3-70B
(TP=4, 4 engines, 128/128 requests). The batched example has not been run. Agent communication
comes after that; the first benchmark problem (cap sets, `src/agent_swarm/problems/`) is written
and tested without agents.

## Layout

| Path | What |
|---|---|
| `aurora/run_el.pbs` | PBS job: stage env/weights/cache to node-local `/tmp`, then run an example |
| `aurora/submit.sh` | `qsub` wrapper with 8b / 70b presets (`--dry-run` prints the command) |
| `aurora/tools/` | `bcast.c` (parallel-FS -> node-local copy), vLLM model-info cache builder |
| `examples/el/` | `batched_inference.py`, `request_driven.py` (ported from GettingStarted) |
| `src/agent_swarm/` | the package: `testing.py` (CPU test double), `problems/capset.py` (cap-set problem, versions A and B, no agents), `eventlog.py` (run log: one file per writer, merged on read), `report.py` (progress chart + table from logs; `python -m agent_swarm.report ROOT --target N`), `board.py` (replay page: the deck as a grid, runs side by side on one clock; `python -m agent_swarm.board RUN_DIR... --out board.html`), `synthetic.py` (SYNTHETIC runs from plain code, only to test the chart) |
| `tests/` | login-node checks that need no GPU |
| `upstream/` | untouched reference copies; see `PROVENANCE.md` |

## Pinned dependency

EL is pinned to commit `a29d88f` (tag `v0.2.0rc2`) in `pyproject.toml`. Do not float it:
upstream examples broke against newer EL because they cloned its latest code.

## Running on Aurora

From the repo root on a login node:

    aurora/submit.sh -A <project> --mode request --model 8b --nodes 2
    aurora/submit.sh -A <project> --mode batched --model 70b --nodes 2

Each job writes to `runs/<jobid>/` (EL logs, checkpoints, the PBS output).

## Login-node checks (no GPU, no allocation)

    module load frameworks
    python -m venv /tmp/swarm-venv --system-site-packages && source /tmp/swarm-venv/bin/activate
    pip install .
    python tests/test_request_driven_plumbing.py

The test prints `concurrent replies reached the caller that asked: False`. That is a
known EL v0.2.0rc2 behaviour (replies on a handle are queued per action name, not per
request), recorded here because agent-to-agent calls will hit it.
