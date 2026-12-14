#!/bin/bash
# A/B(/C...) of Splash builds on live queue traffic: ec_build_ab_live.sh <dir A> <dir B> [<dir C> ...] [minutes a window] [rounds]
# Build dirs are names under /var/www holding ./splash; the numbers after them are the window length and the rounds.
# Windows run A B C A B C ...; the queues are paused only for each switch; engine memory is sampled every minute
# (ec_engine_memory.py), speed, cache and errors per window come from ec_splash_reuse.py, and the commits each queue
# made inside each window from git (committer time, all refs). At the end, and on any exit, the live build in $EC_LIVE
# (default splash-gemma4-next17exp-6raw, live since 2026-12-14) is served again. Splash rotates its log at 00:05 to
# <log>.<day>.gz; a run that crosses midnight reads that day's rotated log plus the current one, later days' hours +24.
# Run detached: nohup ec_build_ab_live.sh A B C 45 2 > out 2>&1 &   Status mid-run: tail ~/.omlx/logs/ec_build_ab_live.log
export LC_NUMERIC=C
TOOL_REV=4
BUILDS=(); NUMS=()
for a in "$@"; do case $a in *[!0-9]*) BUILDS+=("$a");; *) NUMS+=("$a");; esac; done
MIN=${NUMS[0]:-40}; ROUNDS=${NUMS[1]:-2}; LIVE=${EC_LIVE:-splash-gemma4-next17exp-6raw}
FQ=/var/www/energycitizen_worktrees/ec-funders-queue; SQ=/var/www/itcare_worktrees/strategy2027-queue
F=$FQ/queue/PAUSED; G=$SQ/queue/PAUSED
D=$(cd "$(dirname "$0")" && pwd); LOGF=$HOME/.omlx/logs/ec_build_ab_live.log; MEMOUT=$HOME/.omlx/logs/ec_build_ab_live.mem.out
log() { echo "ts=$(date +%Y-%m-%dT%H:%M:%S) $*" | tee -a "$LOGF"; }
[ ${#BUILDS[@]} -ge 2 ] || { log "event=result tool_rev=$TOOL_REV verdict=INVALID(need two builds or more)"; exit 2; }
for s in "${BUILDS[@]}"; do [ -x "/var/www/$s/splash" ] || { log "event=result tool_rev=$TOOL_REV verdict=INVALID(no build dir $s)"; exit 2; }; done
commits() { git -C "$1" log --all --since="$2" --until="$3" --format=%H | wc -l | tr -d ' '; }
# Control: the counter sees the commits of the last day in both queues (zero means a wrong path or ref, not a slow model).
[ "$(commits $FQ '1 day ago' now)" -gt 0 ] && [ "$(commits $SQ '1 day ago' now)" -gt 0 ] \
  || { log "event=result tool_rev=$TOOL_REV verdict=INVALID(commit counter control: no commits in a day)"; exit 2; }
L=$(ls -t ~/.omlx/logs/splash/*gemma*.log | head -1); DAY0=$(date +%F)
# Clock for window bounds: hours count on past 24 once the run crosses midnight.
hms() { if [ "$(date +%F)" = "$DAY0" ]; then date +%T; else date +%T | awk -F: '{printf "%02d:%s:%s", $1 + 24, $2, $3}'; fi; }
# The log the summary reads: the current one, or the start day's rotated log followed by the current one with hours +24.
merged() {
  [ "$(date +%F)" = "$DAY0" ] && { echo "$L"; return; }
  m=$HOME/.omlx/logs/ec_build_ab_live.merged.log
  { gzcat "$L.$DAY0.gz"; awk -F: '/^[0-9][0-9]:/{printf "%02d:%s\n", $1 + 24, substr($0, 4); next} {print}' "$L"; } > "$m"
  echo "$m"
}
# Control: the +24 shift keeps minutes, seconds and the rest of the line.
[ "$(echo '00:05:07 Done · x' | awk -F: '/^[0-9][0-9]:/{printf "%02d:%s\n", $1 + 24, substr($0, 4)}')" = "24:05:07 Done · x" ] \
  || { log "event=result tool_rev=$TOOL_REV verdict=INVALID(midnight shift control)"; exit 2; }
pause() { touch $F $G; pkill -f 'opencode serve --stdio'; }
go() { rm -f $F $G; }
back() { pause; "$D/ec_splash_switch.sh" "$LIVE"; go; log "event=back live=$LIVE"; }
trap back EXIT
log "event=phase_start tool_rev=$TOOL_REV builds=$(IFS=,; echo "${BUILDS[*]}") minutes=$MIN rounds=$ROUNDS"
python3 "$D/ec_engine_memory.py" --minutes $(( MIN * ROUNDS * ${#BUILDS[@]} + 15 )) --every 60 > "$MEMOUT" 2>&1 & MP=$!
W=""; C=""; r=0; LETTERS=ABCDEFGH
while [ $r -lt $ROUNDS ]; do
  i=0
  for s in "${BUILDS[@]}"; do
    n=${LETTERS:$i:1}; i=$((i + 1))
    pause; "$D/ec_splash_switch.sh" "$s" || { log "event=switch_failed build=$s"; exit 1; }; go
    t0=$(hms); d0=$(date '+%Y-%m-%d %H:%M:%S'); log "event=progress window=$n$r round=$r build=$s from=$t0"
    sleep $(( MIN * 60 ))
    d1=$(date '+%Y-%m-%d %H:%M:%S')
    W="$W --window $n$r=$t0-$(hms)"
    C="$C label=$n$r build=$s funders=$(commits $FQ "$d0" "$d1") strategy=$(commits $SQ "$d0" "$d1") minutes=$MIN;"
    grep -a 'Engine failed' "$L" | awk -v t=$t0 '$1>t' | grep -q . && log "event=engine_failed window=$n$r"
  done
  r=$((r + 1))
done
trap - EXIT; back
kill -TERM $MP 2>/dev/null; wait $MP
grep 'event=result' "$MEMOUT" | sed 's/^ts=[^ ]* //' | while read -r line; do log "event=memory $line"; done
python3 "$D/ec_splash_reuse.py" --log "$(merged)" $W 2>&1 | grep 'event=cache\|event=errors\|event=mtp\|event=speed' | sed 's/^ts=[^ ]* //' \
  | while read -r line; do log "event=window $line"; done
echo "$C" | tr ';' '\n' | grep . | while read -r line; do log "event=window event=commits $line"; done
log "event=phase_end tool_rev=$TOOL_REV"
