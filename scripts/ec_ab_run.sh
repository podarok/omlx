#!/bin/bash
export LC_NUMERIC=C  # uk_UA reads "15.2" as 15 in awk and prints 15,2
# One A/B arm: start a private oMLX server (stock app code or the fork run tree), run ec_ab_bench.py, stop it.
#   ec_ab_run.sh <label> <stock|fork> [kv-off]
# Needs: the production model unloaded (memory), ~/.omlx-ec/pkg built from the app package + this branch.
# Leaves: ~/.omlx-ec/base-<label>/logs/{bench.json,bench.err,footprint.txt,server.log}. Cache dir is wiped first.
set -u
LABEL=$1; CODE=$2; KV=${3:-}
R=$HOME/.omlx-ec
A=/Applications/oMLX.app/Contents/Resources
MODEL=Qwen4-35B-A3B-oQ2.5e-mtp
PORT=8001
BASE=$R/base-$LABEL
HERE=$(cd "$(dirname "$0")" && pwd)

if lsof -nP -t -iTCP:$PORT -sTCP:LISTEN >/dev/null; then echo "port $PORT is busy"; exit 2; fi
rm -rf "$BASE"; mkdir -p "$BASE/logs"
cp "$HOME/.omlx/settings.json" "$HOME/.omlx/model_settings.json" "$BASE/"; chmod 600 "$BASE/settings.json"
if [ "$KV" = "kv-off" ]; then
  python3 -I -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); d["models"][sys.argv[2]]["turboquant_kv_enabled"]=False; json.dump(d,open(p,"w"),indent=2)' "$BASE/model_settings.json" "$MODEL"
fi
if [ "$CODE" = "fork" ]; then PKG=$R/pkg; else PKG=$A; fi

( cd "$BASE" && PYTHONPATH=$PKG:$A/Python/framework-mlx-base/lib/python3.11/site-packages \
  exec "$A/Python/cpython-3.11/bin/python3.11" -m omlx.cli serve --base-path "$BASE" \
  --model-dir "$HOME/.omlx/models" --port $PORT --paged-ssd-cache-max-size 3GB > "$BASE/logs/stdout.log" 2>&1 ) &

for _ in $(seq 1 36); do
  curl -s -m 3 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"loaded_count":1' && break
  sleep 5
done
PID=$(lsof -nP -t -iTCP:$PORT -sTCP:LISTEN | head -1)
if [ -z "$PID" ]; then echo "server did not start"; tail -5 "$BASE/logs/stdout.log"; exit 1; fi
echo "label=$LABEL code=$CODE kv=${KV:-on} pid=$PID"

( while kill -0 "$PID" 2>/dev/null; do
    footprint -p "$PID" 2>/dev/null | grep -o "Footprint: [0-9.]* [GM]B" >> "$BASE/logs/footprint.txt"; sleep 3
  done ) &

python3 -I "$HERE/ec_ab_bench.py" --base-path "$BASE" --port $PORT --model $MODEL --label "$LABEL" --chars "${CHARS:-110000}" \
  > "$BASE/logs/bench.json" 2> "$BASE/logs/bench.err"
RC=$?
kill -TERM "$PID"; for _ in $(seq 1 15); do kill -0 "$PID" 2>/dev/null || break; sleep 2; done
kill -0 "$PID" 2>/dev/null && { echo "server $PID did not stop"; exit 1; }

grep "phase_end" "$BASE/logs/bench.err" | sed -E 's/^ts=[^ ]+ event=phase_end //' | cut -c1-220
echo "kv_bits: $(grep -o 'turboquant_kv_bits=[A-Za-z0-9.]*' "$BASE/logs/server.log" | sort -u | tr '\n' ' ')"
echo "footprint_peak_gb: $(awk '{v=$2; if($3=="MB")v=v/1024; if(v>m)m=v} END{printf "%.1f",m}' "$BASE/logs/footprint.txt")   guard_refusals: $(grep -c -i 'memory guard rejected\|Prefill throttled' "$BASE/logs/server.log")   cache: $(du -sh "$BASE/cache" 2>/dev/null | cut -f1)"
echo "errors: $(grep -c -i 'error\|traceback' "$BASE/logs/server.log")   bench_exit=$RC"
exit $RC
