#!/bin/bash
export LC_NUMERIC=C  # uk_UA reads "15.2" as 15 in awk and prints 15,2
# Switch the Splash build oMLX serves Gemma with: ec_splash_switch.sh <dir name under /var/www holding ./splash>.
# Pause the queues first; a switch ends every running request.
# Needs an admin session file (POST /admin/api/login with a cookie jar) at ~/.omlx/ec_admin.jar.
J=$HOME/.omlx/ec_admin.jar; U=http://127.0.0.1:8000; M=gemma-4-26B-A4B-it-oQ3e-mtp
[ -x "/var/www/$1/splash" ] || { echo "no /var/www/$1/splash"; exit 2; }
old=$(pgrep -f 'build/splash serve-native')
curl -s -b $J -X POST $U/admin/api/global-settings -H 'content-type: application/json' -d "{\"splash_path\":\"/var/www/$1/splash\"}" -o /dev/null
# A KILL of an engine inside its start probation (60 s) counts as a failed start; two of them empty the persistent cache
# (2026-12-12, 5 GiB lost). So: unload, wait for the process to leave by itself, KILL only one that will not go.
[ -n "$old" ] && { curl -s -m 60 -b $J -X POST $U/admin/api/models/$M/unload -o /dev/null; for i in 1 2 3 4 5 6 7 8 9 10; do kill -0 $old 2>/dev/null || break; sleep 2; done; kill -KILL $old 2>/dev/null; sleep 2; }
# A load that failed before leaves the model marked unavailable (HTTP 409) until a reload.
curl -s -m 120 -b $J -X POST $U/admin/api/reload -o /dev/null
for i in $(seq 1 12); do c=$(curl -s -m 400 -b $J -X POST $U/admin/api/models/$M/load -o /dev/null -w '%{http_code}'); [ "$c" = 200 ] && break; sleep 5; done
echo "load $c: $(pgrep -fl 'build/splash serve-native' | grep -o 'splash-gemma4-[a-z0-9]*' | head -1)"
[ "$c" = 200 ]
