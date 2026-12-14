#!/bin/bash
# Stop the model servers that serve_vllm.sh started (only the pids it recorded).
#   aurora/stop_servers.sh OUT_DIR
[ $# -eq 1 ] || { echo "usage: $0 OUT_DIR"; exit 2; }
while read -r pid; do
    [ -n "$pid" ] && kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null
done < "$1/servers.pids"
