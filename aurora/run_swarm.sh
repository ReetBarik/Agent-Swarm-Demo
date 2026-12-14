#!/bin/bash
# Run one swarm over several nodes: one runner per node, each using the model servers on its own node.
#
#   aurora/run_swarm.sh BUNDLE RUN_DIR SERVERS_DIR [runner options...]
#
#   BUNDLE       launch bundle folder (see src/agent_swarm/swarm.py)
#   RUN_DIR      new run folder (on the shared file system; every node must see it)
#   SERVERS_DIR  holds srv0/urls.txt, srv1/urls.txt, ... written by serve_vllm.sh: srv<r> goes with node r.
#                Use "-" to pass no servers (for --fake dry runs).
#   options      passed to the runner on every node, e.g. --set n=6 --set parts=64 --arm notes
#
# Nodes: $NODES (space separated), else the distinct hosts of $PBS_NODEFILE, in order. Rank r runs on the
# r-th node; agent n of the bundle runs on node n % (number of nodes). Run this from the head node.
# STATUS: single-machine behaviour is tested; the ssh launch itself is only checked in a dry run on one node
# (unverified on a real multi-node allocation until it has been used on one).

if [ $# -lt 3 ]; then sed -n '2,16p' "$0"; exit 2; fi
BUNDLE=$(readlink -f "$1"); RUN=$(readlink -m "$2"); SERVERS=$3; shift 3
REPO=$(cd "$(dirname "$0")/.." && pwd)
if [ -n "${NODES:-}" ]; then read -ra NODE <<< "$NODES"; else mapfile -t NODE < <(awk '!s[$0]++' "$PBS_NODEFILE"); fi
M=${#NODE[@]}
[ "$M" -ge 1 ] || { echo "no nodes: set NODES or run inside a PBS job" >&2; exit 1; }
ARGS=$(printf ' %q' "$@")

pids=()
for r in $(seq 0 $((M - 1))); do
    url=""
    if [ "$SERVERS" != "-" ]; then
        url=$(paste -sd, "$SERVERS/srv$r/urls.txt") || { echo "missing $SERVERS/srv$r/urls.txt" >&2; exit 1; }
        url="--base-url $url"
    fi
    ssh -n -o BatchMode=yes "${NODE[$r]}" "bash -l -c 'module load frameworks >/dev/null 2>&1; cd $REPO && PYTHONPATH=src python -m agent_swarm.runner $BUNDLE $RUN $url --node-rank $r --node-count $M $ARGS'" \
        < /dev/null > "$RUN.node$r.out" 2>&1 &
    pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
cat "$RUN.node0.out"
exit $rc
