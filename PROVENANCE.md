# Provenance

The first commit (`43713ce`) holds the files below copied **unmodified** from their
sources. Files that became part of this project were then moved out of `upstream/` with
`git mv` and edited, so history follows them. To see every local change to a file:

    git diff -M 43713ce HEAD -- <new path>

What is left in `upstream/` is reference material that is not (yet) part of the code.

## 1. argonne-lcf/GettingStarted

- URL: https://github.com/argonne-lcf/GettingStarted
- Commit: `d9697b3f02981fa6f1c7eb6bd2d3e8d1b48d80a8` (2026-10-06)
- Path copied: `AI_ML/LLM_Inference/` (Aurora files only). Not copied: MPI examples,
  Polaris scripts, plots, sample prompts, the rest of the repo.
- License: the repository has no top-level LICENSE file, and its README does not mention
  one (checked at the commit above). Treat these files as reference material and confirm
  terms with ALCF before redistributing.

| Upstream file (under `AI_ML/LLM_Inference/`) | Now at | Changes |
|---|---|---|
| `EL/EL_batched_inference.py` | `examples/el/batched_inference.py` | none yet |
| `EL/EL_request_driven.py` | `examples/el/request_driven.py` | ported to pinned EL: `invoke_all` -> `invoke_all_children`; per-pool `stop(actor_id=...)` |
| `EL/utils.py` | `examples/el/utils.py` | none |
| `EL/sub_el_batched_aurora_llama8B.sh` | `aurora/run_el.pbs` | merged with the other three `sub_el_*_aurora_*.sh` into one parameterized script; EL installed from the pinned ref instead of `git clone` of its latest code; `HF_TOKEN` check is a warning; sets the ALCF proxy (`proxy.alcf.anl.gov:3128`) when none is set, because compute nodes cannot reach PyPI/GitHub directly (verified 2026-12-14); optional `SKIP_STAGING=1` reuses venv/weights/cache already in node `/tmp`; optional `STAGE_ONLY=1` exits right after staging (for runs that are not the EL examples); runs in `runs/<jobid>/` (rewritten enough that git does not detect the rename: diff against `EL/sub_el_batched_aurora_llama8B.sh` at `43713ce`) |
| `EL/sub_el_batched_aurora_llama70B.sh`, `EL/sub_el_request_aurora_llama{8B,70B}.sh` | (removed) | replaced by `aurora/run_el.pbs` + `aurora/submit.sh` presets |
| `utils/bcast.c` | `aurora/tools/bcast.c` | none |
| `utils/vllm_build_model_cache.py` | `aurora/tools/vllm_build_model_cache.py` | none |
| `README.md`, `EL/README.md` | `upstream/GettingStarted/AI_ML/LLM_Inference/` | untouched reference docs |

`bcast.c` and `vllm_build_model_cache.py` are byte-identical to the copies in
`/flare/datasets/softwares/` on Aurora (checked 2026-12-14).

## 2. argonne-lcf/ensemble_launcher

- URL: https://github.com/argonne-lcf/ensemble_launcher
- Commit: `a29d88f3f50f85b3f136dd5d0953bbc82a0d51c9` (2026-11-20, tag `v0.2.0rc2`)
- Path copied: `LICENSE` (BSD 3-Clause), `examples/agents/pydantic/` (untouched reference
  for the agent work, in `upstream/ensemble_launcher/`).
- Ensemble Launcher itself is **not** vendored. It is a dependency pinned to the commit
  above in `pyproject.toml`. PyPI only has 0.1.0, which is older.

## Why `request_driven.py` was changed

The upstream script calls `pool_handle.invoke_all(...)` and `pool_handle.stop()`. At the
pinned EL commit `ActorPool` has no `invoke_all` (removed in "revamped actors",
2026-06-25; it now has `invoke_all_children`), and every handle call needs an explicit
`actor_id`. The upstream scripts also cloned EL's latest code at job time, so they could
break whenever EL changed. `tests/test_request_driven_plumbing.py` exercises the ported
calls against the pinned EL without GPUs.
