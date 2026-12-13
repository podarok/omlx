#!/bin/bash
# A/B of two Splash builds on live queue traffic: ec_build_ab_live.sh <A dir> <B dir> [minutes a window] [rounds]
# Windows run A B A B ...; the queues are paused only for each switch; engine memory is sampled every minute
# (ec_engine_memory.py) and speed, cache and errors per window come from ec_splash_reuse.py. At the end, and on
# any exit, the live build in $EC_LIVE (default splash-gemma4-next16fit-snap-keep, live since 2026-12-13 19:00) is served again.
# Run detached: nohup ec_build_ab_live.sh A B 40 2 > out 2>&1 &   Status mid-run: tail ~/.omlx/logs/ec_build_ab_live.log
export LC_NUMERIC=C
TOOL_REV=2
A=$1; B=$2; MIN=${3:-40}; ROUNDS=${4:-2}; LIVE=${EC_LIVE:-splash-gemma4-next16fit-snap-keep}
F=/var/www/energycitizen_worktrees/ec-funders-queue/queue/PAUSED; G=/var/www/itcare_worktrees/strategy2027-queue/queue/PAUSED
D=$(cd "$(dirname "$0")" && pwd); LOGF=$HOME/.omlx/logs/ec_build_ab_live.log; MEMOUT=$HOME/.omlx/logs/ec_build_ab_live.mem.out
log() { echo "ts=$(date +%Y-%m-%dT%H:%M:%S) $*" | tee -a "$LOGF"; }
[ -x "/var/www/$A/splash" ] && [ -x "/var/www/$B/splash" ] || { log "event=result tool_rev=$TOOL_REV verdict=INVALID(no build dir)"; exit 2; }
L=$(ls -t ~/.omlx/logs/splash/*gemma*.log | head -1)
pause() { touch $F $G; pkill -f 'opencode serve --stdio'; }
go() { rm -f $F $G; }
back() { pause; "$D/ec_splash_switch.sh" "$LIVE"; go; log "event=back live=$LIVE"; }
trap back EXIT
log "event=phase_start tool_rev=$TOOL_REV a=$A b=$B minutes=$MIN rounds=$ROUNDS"
python3 "$D/ec_engine_memory.py" --minutes $(( MIN * ROUNDS * 2 + 15 )) --every 60 > "$MEMOUT" 2>&1 & MP=$!
W=""; r=0
while [ $r -lt $ROUNDS ]; do
  for arm in "A:$A" "B:$B"; do
    n=${arm%%:*}; s=${arm#*:}
    pause; "$D/ec_splash_switch.sh" "$s" || { log "event=switch_failed build=$s"; exit 1; }; go
    t0=$(date +%T); log "event=progress window=$n round=$r build=$s from=$t0"
    sleep $(( MIN * 60 ))
    W="$W --window $n$r=$t0-$(date +%T)"
    grep -a 'Engine failed' "$L" | awk -v t=$t0 '$1>t' | grep -q . && log "event=engine_failed window=$n$r"
  done
  r=$((r + 1))
done
trap - EXIT; back
kill -TERM $MP 2>/dev/null; wait $MP
grep 'event=result' "$MEMOUT" | sed 's/^ts=[^ ]* //' | while read -r line; do log "event=memory $line"; done
python3 "$D/ec_splash_reuse.py" --log "$L" $W 2>&1 | grep 'event=cache\|event=errors\|event=mtp\|event=speed' | sed 's/^ts=[^ ]* //' \
  | while read -r line; do log "event=window $line"; done
log "event=phase_end tool_rev=$TOOL_REV"
