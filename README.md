# Agent-Swarm-Demo

Coordinating swarms of LLM agents on Aurora, built on
[Ensemble Launcher](https://github.com/argonne-lcf/ensemble_launcher) (EL).

**Status:** step 1, reproducing the batched and request-driven vLLM inference examples from
ALCF's GettingStarted repo on a pinned EL. Verified on 2 Aurora nodes (2026-12-14): the
request-driven example ran with Llama-3.1-8B (24 engines, 768/768 requests) and Llama-3.3-70B
(TP=4, 4 engines, 128/128 requests). The batched example has not been run. Agent communication
comes after that. The cap-set demo (`examples/capset/`) is written and tested without agents.

## Design rule: infrastructure here, problems with the scientist

`src/agent_swarm/` is the infrastructure. It starts the model servers and agents, gives agents
a way to call the model and (later) to message each other, enforces limits and groups, and
records every event in one log format. It does not decide what agents do. The problem, its
checker, the prompts, the roles, the tools and the agent loop belong to whoever uses it, and
they supply them when they launch. A demo problem therefore lives under `examples/` and is
written the way a scientist would write it. The framework never imports it.

## Layout

| Path | What |
|---|---|
| `aurora/run_el.pbs` | PBS job: stage env/weights/cache to node-local `/tmp`, then run an example |
| `aurora/submit.sh` | `qsub` wrapper with 8b / 70b presets (`--dry-run` prints the command) |
| `aurora/tools/` | `bcast.c` (parallel-FS -> node-local copy), vLLM model-info cache builder |
| `examples/el/` | `batched_inference.py`, `request_driven.py` (ported from GettingStarted) |
| `src/agent_swarm/` | the infrastructure package: `testing.py` (CPU test double), `eventlog.py` (run log: one file per writer, merged on read), `report.py` (progress chart and table from any run's logs; `python -m agent_swarm.report ROOT --target N`) |
| `examples/capset/` | the cap-set demo, as a scientist's own problem: `capset_problem.py` (the card game, versions A and B), `capset_synthetic.py` (made-up runs to test the tools), `capset_board.py` (replay page; `python examples/capset/capset_board.py RUN_DIR... --out board.html`), `tests/` |
| `tests/` | login-node checks of the infrastructure that need no GPU |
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
