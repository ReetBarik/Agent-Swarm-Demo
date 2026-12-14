# Provenance

Everything under `upstream/` is copied **unmodified** from the sources below, in the
first commit of this repo. Later commits change or replace these files, so
`git diff <first-commit> -- upstream/` shows every local change.

## 1. argonne-lcf/GettingStarted

- URL: https://github.com/argonne-lcf/GettingStarted
- Commit: `d9697b3f02981fa6f1c7eb6bd2d3e8d1b48d80a8` (2026-10-06)
- Path copied: `AI_ML/LLM_Inference/` (Aurora files only)
  - `README.md`
  - `EL/README.md`, `EL/EL_batched_inference.py`, `EL/EL_request_driven.py`, `EL/utils.py`
  - `EL/sub_el_{batched,request}_aurora_{llama8B,llama70B}.sh`
  - `utils/bcast.c`, `utils/vllm_build_model_cache.py`
- Not copied: MPI examples, Polaris scripts, plots, sample prompts, rest of the repo.
- License: the repository has no top-level LICENSE file, and its README does not mention
  one (checked at the commit above). Treat these files as reference material and confirm
  terms with ALCF before redistributing.

## 2. argonne-lcf/ensemble_launcher

- URL: https://github.com/argonne-lcf/ensemble_launcher
- Commit: `a29d88f3f50f85b3f136dd5d0953bbc82a0d51c9` (2026-11-20, tag `v0.2.0rc2`)
- Path copied: `LICENSE` (BSD 3-Clause), `examples/agents/pydantic/`
- Ensemble Launcher itself is **not** vendored. It is a dependency, to be pinned to the
  commit above.

## Known issues in the extracted files

- `EL/EL_request_driven.py` calls `pool_handle.invoke_all(...)`, which does not exist on
  `ActorPool` at the EL commit above (it has `invoke_children` / `invoke_all_children`).
  Found by reading the code; not yet run.
- The `sub_el_*.sh` scripts `git clone` EL at job time with no version pinned.
