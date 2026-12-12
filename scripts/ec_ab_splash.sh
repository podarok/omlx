#!/bin/bash
export LC_NUMERIC=C  # uk_UA reads "15.2" as 15 in awk and prints 15,2
# One A/B arm on Splash: the oMLX production config of Qwen4 + DFlash2 mapped to `splash serve` flags.
#   ec_ab_splash.sh <label> [extra splash flags...]
#   Other build: EC_NAME=<served name> EC_MODEL_DIR=<GGUF file, or GGUF/MLX folder>
#   Other Splash: EC_SPLASH=<path to a splash launcher>; other draft: EC_DRAFT=<folder>
# Needs: oMLX stopped (memory), `splash` on PATH. Leaves ~/.omlx-ec/base-<label>/logs/.
#
# oMLX setting (~/.omlx)                          -> Splash flag
#   model folder mlx-community/...-oQ2.5e-mtp     -> --model-dir <folder> --model local/<name>
#   dflash_draft_model (RadixArk ...-Dflash2)      -> --draft-model <folder>
#   max_context_window 262144                      -> --max-context 256K
#   memory guard custom ceiling 28 GB              -> --max-memory ${SPLASH_MAX_MEMORY:-auto} (Metal only, not RSS)
#   qwen4_ple_ssd_offload true                     -> --ple-memory auto (default)
#   turboquant_kv affine8                          -> --kv-format int8 (default)
#   ssd_cache_max_size 15GB, kept across restarts  -> --persistent-cache --cache-dir <dir> --max-cache-disk 12G (test)
#   pinned model                                   -> --idle-release off
#   one loop client                                -> --max-concurrent-requests 2
#   temperature 1.0 / top_p 0.95 / top_k 20        -> family defaults, nothing to pass
#   max_tokens 16384, thinking budget off          -> per request, nothing to pass
#   dflash block, verify mode adaptive             -> --verify-rows auto (default)
#   mtp, ANE prefill, specprefill, hot cache       -> no equivalent
set -u
LABEL=$1; shift
R=$HOME/.omlx-ec
MODELS=$HOME/.omlx/models
NAME=${EC_NAME:-Qwen4-35B-A3B-oQ2.5e-mtp}
MODEL_DIR=${EC_MODEL_DIR:-$MODELS/mlx-community/$NAME}
PORT=8001
BASE=$R/base-$LABEL
HERE=$(cd "$(dirname "$0")" && pwd)

if lsof -nP -t -iTCP:$PORT -sTCP:LISTEN >/dev/null; then echo "port $PORT is busy"; exit 2; fi
rm -rf "$BASE"; mkdir -p "$BASE/logs" "$BASE/cache"; echo '{}' > "$BASE/settings.json"

MEM=()
if [ -n "${SPLASH_MAX_MEMORY:-}" ]; then MEM=(--max-memory "$SPLASH_MAX_MEMORY"); fi
SPLASH=${EC_SPLASH:-splash}
DRAFT=${EC_DRAFT:-$MODELS/incoai/Qwen4-35B-A3B-DFlash2}
"$SPLASH" serve --model "local/$NAME" --model-dir "$MODEL_DIR" \
  --draft-model "$DRAFT" --offline --port $PORT \
  --max-context "${SPLASH_MAX_CONTEXT:-256K}" ${MEM[@]+"${MEM[@]}"} \
  --persistent-cache --cache-dir "$BASE/cache" --max-cache-disk 12G \
  --idle-release off --max-concurrent-requests "${EC_CONCURRENT:-2}" --served-model-name "$NAME" --no-webui "$@" \
  > "$BASE/logs/server.log" 2>&1 &
SRV=$!

for _ in $(seq 1 240); do
  curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/ready 2>/dev/null | grep -q 200 && break
  kill -0 "$SRV" 2>/dev/null || break
  sleep 5
done
PID=$(pgrep -f "engine/splash serve-native" | head -1)
if [ -z "$PID" ]; then echo "splash did not start"; tail -15 "$BASE/logs/server.log"; exit 1; fi
echo "label=$LABEL engine=$SPLASH $("$SPLASH" --version 2>&1 | head -1) pid=$PID flags=$*"
grep -i -E "context|memory|plan|ple|expert|draft|kv" "$BASE/logs/server.log" | head -12 | cut -c1-220

( while kill -0 "$PID" 2>/dev/null; do
    footprint -p "$PID" 2>/dev/null | grep -o "Footprint: [0-9.]* [GM]B" >> "$BASE/logs/footprint.txt"; sleep 3
  done ) &

python3 -I "$HERE/ec_ab_bench.py" --base-path "$BASE" --port $PORT --model "local/$NAME" --label "$LABEL" \
  --chars "${CHARS:-110000}" --long-chars "${LONG_CHARS:-0}" --streams "${STREAMS:-0}" > "$BASE/logs/bench.json" 2> "$BASE/logs/bench.err"
RC=$?
pkill -TERM -f "server.server .*Splash/models"; for _ in $(seq 1 15); do pgrep -f "serve-native" >/dev/null || break; sleep 2; done
pgrep -f "serve-native" >/dev/null && { echo "splash did not stop"; exit 1; }

grep "phase_end" "$BASE/logs/bench.err" | sed -E 's/^ts=[^ ]+ event=phase_end //' | cut -c1-220
grep -v "phase_\|progress" "$BASE/logs/bench.err" | tail -3 | cut -c1-300
echo "footprint_peak_gb: $(awk '{v=$2; if($3=="MB")v=v/1024; if(v>m)m=v} END{printf "%.1f",m}' "$BASE/logs/footprint.txt")   cache: $(du -sh "$BASE/cache" 2>/dev/null | cut -f1)   bench_exit=$RC"
exit $RC
