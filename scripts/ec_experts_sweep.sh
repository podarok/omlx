#!/bin/bash
# P39 sweep: for each build dir, pause the queues, switch to it, run ec_experts_quality.py, then return to live.
#   ec_experts_sweep.sh <reference label> <dir> [<dir> ...]     labels are the dir names' -e<suffix> (e.g. e4raw)
# The queues stay paused for the whole sweep (a variant must not serve them); on any exit the live build in
# $EC_LIVE (default splash-gemma4-next14ns-snap-keep) is served again and the queues resume.
# Run detached: nohup ec_experts_sweep.sh live2-r8a DIR... > out 2>&1 &   Status: tail ~/.omlx/logs/ec_experts_sweep.log
export LC_NUMERIC=C
TOOL_REV=1
REF=$1; shift; LIVE=${EC_LIVE:-splash-gemma4-next14ns-snap-keep}
F=/var/www/energycitizen_worktrees/ec-funders-queue/queue/PAUSED; G=/var/www/itcare_worktrees/strategy2027-queue/queue/PAUSED
D=$(cd "$(dirname "$0")" && pwd); LOGF=$HOME/.omlx/logs/ec_experts_sweep.log
log() { echo "ts=$(date +%Y-%m-%dT%H:%M:%S) $*" | tee -a "$LOGF"; }
for s in "$@"; do [ -x "/var/www/$s/splash" ] || { log "event=result tool_rev=$TOOL_REV verdict=INVALID(no build dir $s)"; exit 2; }; done
python3 "$D/ec_experts_quality.py" --selftest >/dev/null 2>&1 || { log "event=result tool_rev=$TOOL_REV verdict=INVALID(selftest)"; exit 2; }
back() { "$D/ec_splash_switch.sh" "$LIVE"; rm -f $F $G; log "event=back live=$LIVE"; }
trap back EXIT
log "event=phase_start tool_rev=$TOOL_REV reference=$REF variants=$#"
touch $F $G; pkill -f 'opencode serve --stdio'
i=0
for s in "$@"; do
  i=$((i + 1)); label=${s##*-}
  "$D/ec_splash_switch.sh" "$s" || { log "event=switch_failed build=$s"; continue; }
  grep -a 'Routed experts' "$(ls -t ~/.omlx/logs/splash/*gemma*.log | head -1)" | tail -1 | sed 's/^/routing: /'
  log "event=progress variant=$label done=$((i - 1)) total=$#"
  r=$(python3 "$D/ec_experts_quality.py" --label "$label" --reference "$REF" 2>/dev/null | tail -1)
  log "event=variant build=$s $r"
done
log "event=phase_end tool_rev=$TOOL_REV"
