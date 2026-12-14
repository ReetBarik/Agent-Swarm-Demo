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
# STATUS: written from the settings of Ensemble Launcher's start_vllm_server.sh. Verified on compute
# nodes with 4 servers per node; many at once needed the staggered start and restarts added below.
# Env: STAGGER (s between launches, default 3), START_RETRIES (default 3), SERVE_TIMEOUT (default 900).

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

# Starting many servers at the same instant makes some of them die during start-up (12 at once on
# one node: about half failed with "Engine core initialization failed", cause not found). So we start
# them a few seconds apart and restart any that die, up to START_RETRIES times each.
STAGGER=${STAGGER:-3}            # seconds between launches
START_RETRIES=${START_RETRIES:-3}

launch() {   # launch server i (attempt number $2)
    local i=$1 first mask port extra=()
    first=$((i * TP)); mask=$(seq -s, $first $((first + TP - 1)))
    port=$((BASE_PORT + i))
    [ "$TP" -gt 1 ] && extra=(--tensor-parallel-size "$TP" --distributed-executor-backend mp)
    [ -f "$OUT/vllm-$i.log" ] && mv "$OUT/vllm-$i.log" "$OUT/vllm-$i.failed-$(($2 - 1)).log"
    ZE_AFFINITY_MASK=$mask setsid nohup vllm serve "$MODEL" --host "$HOST" --port "$port" \
        --max-model-len 8192 --gpu-memory-utilization 0.90 --enforce-eager --dtype bfloat16 \
        "${extra[@]}" > "$OUT/vllm-$i.log" 2>&1 < /dev/null &
    echo $! >> "$OUT/servers.pids"
}
alive() {    # is a server process for server i running? (independent of how it was started)
    pgrep -f -- "vllm serve .*--port $((BASE_PORT + $1)) " > /dev/null
}

attempts=(); done_=()
for i in $(seq 0 $((N - 1))); do
    attempts[$i]=1; done_[$i]=0
    launch "$i" 1
    echo "http://$HOST:$((BASE_PORT + i))/v1" >> "$OUT/urls.txt"
    sleep "$STAGGER"
done

# wait until every server answers (model loading takes a while); restart the ones that died; give up at the deadline
deadline=$((SECONDS + ${SERVE_TIMEOUT:-900}))
remaining=$N
while [ "$remaining" -gt 0 ]; do
    for i in $(seq 0 $((N - 1))); do
        [ "${done_[$i]}" = 1 ] && continue
        url="http://$HOST:$((BASE_PORT + i))/v1"
        if curl --noproxy '*' -sf -m 5 "$url/models" > /dev/null; then
            done_[$i]=1; remaining=$((remaining - 1)); echo "ready: $url" >&2
        elif ! alive "$i"; then
            if [ "${attempts[$i]}" -ge "$START_RETRIES" ]; then
                echo "server $i died ${attempts[$i]} times, giving up (see $OUT/vllm-$i*.log)" >&2; exit 1
            fi
            attempts[$i]=$((attempts[$i] + 1))
            echo "server $i died, restarting (attempt ${attempts[$i]})" >&2
            launch "$i" "${attempts[$i]}"
        fi
    done
    [ "$remaining" -eq 0 ] && break
    if [ $SECONDS -ge $deadline ]; then echo "timed out waiting for servers (see $OUT/vllm-*.log)" >&2; exit 1; fi
    sleep 5
done
paste -sd, "$OUT/urls.txt"
