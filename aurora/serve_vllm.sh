#!/bin/bash
# Start model servers on THIS node, one per group of GPU tiles, and wait until they answer.
#
#   aurora/serve_vllm.sh MODEL N_SERVERS TP BASE_PORT OUT_DIR
#
#   MODEL       model id as staged under $HF_HOME/hub (default HF_HOME=/tmp/hf_home, see run_el.pbs)
#   N_SERVERS   how many servers to start on this node
#   TP          tiles per server (tensor parallel size); server i uses tiles i*TP .. i*TP+TP-1
#   BASE_PORT   server i listens on BASE_PORT+i
#   OUT_DIR     logs (OUT_DIR/vllm-<i>.log), pids (OUT_DIR/servers.pids), addresses (OUT_DIR/urls.txt)
#
# Prints the server addresses, comma separated, ready for:
#   python -m agent_swarm.runner BUNDLE RUN_DIR --base-url "$(cat OUT_DIR/urls.txt)"
# Stop them with: aurora/stop_servers.sh OUT_DIR
#
# STATUS: written from the settings of Ensemble Launcher's start_vllm_server.sh. Not yet run
# on a compute node.

if [ $# -ne 5 ]; then sed -n '2,16p' "$0"; exit 2; fi
MODEL=$1; N=$2; TP=$3; BASE_PORT=$4; OUT=$5
mkdir -p "$OUT"; : > "$OUT/servers.pids"; : > "$OUT/urls.txt"

# modules first: Lmod's own init script fails under `set -u`
module load frameworks > /dev/null || { echo "module load frameworks failed" >&2; exit 1; }
set -u
[ -f /tmp/_env/bin/activate ] && source /tmp/_env/bin/activate
export HF_HOME=${HF_HOME:-/tmp/hf_home}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-/tmp/hf_home/hub/.vllm_cache}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR=/tmp
export ZE_FLAT_DEVICE_HIERARCHY=FLAT VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
export CCL_PROCESS_LAUNCHER=None OCL_ICD_FILENAMES="libintelocl.so" FI_MR_CACHE_MONITOR=userfaultfd
unset ONEAPI_DEVICE_SELECTOR
HOST=$(hostname)

for i in $(seq 0 $((N - 1))); do
    first=$((i * TP)); mask=$(seq -s, $first $((first + TP - 1)))
    port=$((BASE_PORT + i))
    extra=()
    [ "$TP" -gt 1 ] && extra=(--tensor-parallel-size "$TP" --distributed-executor-backend mp)
    ZE_AFFINITY_MASK=$mask setsid nohup vllm serve "$MODEL" --host "$HOST" --port "$port" \
        --max-model-len 8192 --gpu-memory-utilization 0.90 --enforce-eager --dtype bfloat16 \
        "${extra[@]}" > "$OUT/vllm-$i.log" 2>&1 < /dev/null &
    echo $! >> "$OUT/servers.pids"
    echo "http://$HOST:$port/v1" >> "$OUT/urls.txt"
done

# wait until every server answers (model loading takes a while), or give up
deadline=$((SECONDS + ${SERVE_TIMEOUT:-900}))
for url in $(cat "$OUT/urls.txt"); do
    until curl --noproxy '*' -sf -m 5 "$url/models" > /dev/null; do
        if [ $SECONDS -ge $deadline ]; then echo "timed out waiting for $url (see $OUT/vllm-*.log)" >&2; exit 1; fi
        sleep 5
    done
    echo "ready: $url" >&2
done
paste -sd, "$OUT/urls.txt"
