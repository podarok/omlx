#!/bin/bash
export LC_NUMERIC=C  # uk_UA reads "15.2" as 15 in awk and prints 15,2
# Cold prefill of the loaded Splash model through oMLX: ec_cold_prefill.sh <arm> <runs> [model]
# Each run sends an 8K and a 48K prompt whose first line is unique, so nothing comes from the cache.
# Control: each prompt asks for a value that is in it (497); a wrong answer marks the run invalid.
# Log: ~/.omlx/logs/ec_cold_prefill.log (logfmt). Reads Splash's own "TTFT of request" and "Done" lines.
TOOL_REV=1
ARM=${1:?arm label}; RUNS=${2:?runs}; M=${3:-gemma-4-26B-A4B-it-oQ3e-mtp}; U=http://127.0.0.1:8000
OUT=~/.omlx/logs/ec_cold_prefill.log
K=$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.omlx/settings.json")))["auth"]["api_key"])')
L=$(ls -t ~/.omlx/logs/splash/*.log | head -1)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
log() { echo "ts=$(date +%FT%T) $*" | tee -a "$OUT"; }
ask() { # size-label lines record
  f=$T/p.txt
  { echo "Measurement journal, series $ARM-$RANDOM$RANDOM."
    i=1; while [ $i -le $2 ]; do echo "Record $i: station $((i*7%991)) has voltage $((480+i%60)) V and current $((i*13%97)) A."; i=$((i+1)); done
    echo; echo "What is the voltage in record number $3? Answer with the number only."; } > $f
  a=$(wc -l < "$L")
  jq -n --arg m "$M" --rawfile p $f '{model:$m,max_tokens:300,temperature:0,messages:[{role:"user",content:$p}]}' > $T/q.json
  ans=$(curl -s -m 1200 $U/v1/chat/completions -H "authorization: Bearer $K" -H 'content-type: application/json' -d @$T/q.json | jq -r '.choices[0].message.content' | tr -d '\n ' | cut -c1-20)
  tail -n +$((a+1)) "$L" > $T/new.log
  own=$(grep -a 'TTFT of request' $T/new.log | tail -1 | sed 's/.*own prefill \([0-9.]*\).*/\1/')
  done_line=$(grep -a ' Done ' $T/new.log | tail -1)
  input=$(echo "$done_line" | sed 's/.* input \([0-9,]*\) .*/\1/' | tr -d ,)
  cached=$(echo "$done_line" | sed 's/.* cached \([0-9,]*\) .*/\1/' | tr -d ,)
  ttft=$(echo "$done_line" | sed 's/.*TTFT \([0-9.]*\)s.*/\1/')
  ok=no; [ "$ans" = "497" ] && ok=yes
  log "event=result tool_rev=$TOOL_REV arm=$ARM run=$r size=$1 input=$input cached=$cached own_prefill_ms=$own ttft_s=$ttft answer=$ans control_ok=$ok"
}
log "event=phase_start tool_rev=$TOOL_REV arm=$ARM runs=$RUNS model=$M"
r=1; while [ $r -le $RUNS ]; do ask 8k 260 137; ask 48k 1480 1337; r=$((r+1)); done
# EC_BIG=1: one more prompt of about 146K tokens (5,600 records, the value asked is deep in it), about 9 minutes.
[ -n "${EC_BIG:-}" ] && { r=big; ask 146k 5600 5117; }
log "event=phase_end tool_rev=$TOOL_REV arm=$ARM"
