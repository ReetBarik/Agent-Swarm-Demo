#!/bin/bash
# Submit an EL inference run to Aurora's PBS queue.
#
#   aurora/submit.sh -A PROJECT [--mode batched|request] [--model 8b|70b]
#                    [--nodes N] [--walltime HH:MM:SS] [--queue Q] [--dry-run]
#
# Presets (same values as the upstream per-model scripts):
#   8b  : meta-llama/Llama-3.1-8B-Instruct, TP_SIZE=1, ENGINES_PER_NODE=12
#   70b : meta-llama/Llama-3.3-70B-Instruct, TP_SIZE=4, ENGINES_PER_NODE=2
#
# --dry-run prints the qsub command without submitting (nothing is charged).
set -e

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PROJECT=""
MODE="request"
SIZE="8b"
NODES=2
WALLTIME="00:30:00"
QUEUE="debug-scaling"
DRY_RUN=0

usage() { sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    -A|--project)  PROJECT="$2"; shift 2 ;;
    --mode)        MODE="$2"; shift 2 ;;
    --model)       SIZE="$2"; shift 2 ;;
    --nodes)       NODES="$2"; shift 2 ;;
    --walltime)    WALLTIME="$2"; shift 2 ;;
    --queue)       QUEUE="$2"; shift 2 ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage 0 ;;
    *) echo "Unknown argument: $1" >&2; usage 1 ;;
  esac
done

[[ -n "${PROJECT}" ]] || { echo "Error: -A PROJECT is required" >&2; exit 1; }
[[ "${MODE}" == "batched" || "${MODE}" == "request" ]] \
  || { echo "Error: --mode must be batched or request" >&2; exit 1; }

case "${SIZE}" in
  8b)  MODEL="meta-llama/Llama-3.1-8B-Instruct"; TP_SIZE=1; ENGINES_PER_NODE=12 ;;
  70b) MODEL="meta-llama/Llama-3.3-70B-Instruct"; TP_SIZE=4; ENGINES_PER_NODE=2 ;;
  *) echo "Error: --model must be 8b or 70b" >&2; exit 1 ;;
esac

CMD=(qsub
  -A "${PROJECT}"
  -q "${QUEUE}"
  -l "select=${NODES}"
  -l "walltime=${WALLTIME}"
  -v "MODE=${MODE},MODEL=${MODEL},TP_SIZE=${TP_SIZE},ENGINES_PER_NODE=${ENGINES_PER_NODE}"
  "${REPO_DIR}/aurora/run_el.pbs")

echo "cd ${REPO_DIR} && ${CMD[*]}"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  exit 0
fi
cd "${REPO_DIR}"
"${CMD[@]}"
