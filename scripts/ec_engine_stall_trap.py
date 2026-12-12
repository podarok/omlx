#!/usr/bin/env python3
"""Take a stack sample of the Splash engine when it goes silent with requests in flight.

The engine failed three times on 2026-12-12 with "native loop did not answer status within 30 s" and left no
stack. This watcher reads the engine log every few seconds; when requests are in flight and the log has had no
new line for --quiet seconds, it runs `sample <pid> 5` once and waits for the log to move before arming again.

  ec_engine_stall_trap.py --log <splash log> [--quiet 20] [--out ~/.omlx/logs/stall-samples]
  ec_engine_stall_trap.py --selftest

Log (logfmt): ~/.omlx/logs/ec_engine_stall_trap.log
"""
import argparse
import pathlib
import re
import subprocess
import sys
import time

TOOL_REV = "1"
LOG = pathlib.Path.home() / ".omlx/logs/ec_engine_stall_trap.log"
STARTED = re.compile(r"^\d\d:\d\d:\d\d Started · request (\d+) ")
ENDED = re.compile(r"^\d\d:\d\d:\d\d (?:Done|Error|Cancelled|Stopped) · request (\d+)\b")
RESTART = re.compile(r"^\d\d:\d\d:\d\d (?:Ready ·|Engine restarted)")


def log(**kv):
    line = "ts=" + time.strftime("%Y-%m-%dT%H:%M:%S") + " " + " ".join(f"{k}={v}" for k, v in kv.items())
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def in_flight(lines):
    """Request numbers started and not ended since the engine's last start."""
    live = set()
    for line in lines:
        if RESTART.match(line):
            live.clear()
        elif m := STARTED.match(line):
            live.add(m.group(1))
        elif m := ENDED.match(line):
            live.discard(m.group(1))
    return live


def selftest():
    lines = ["10:00:00 Started · request 1 · input 9 · cached 0 · reuse ended: x · effort low",
             "10:00:01 Started · request 2 · input 9 · cached 0 · reuse ended: x · effort low",
             "10:00:02 Done · request 1 · input 9 · cached 0 · output 3"]
    ok = (in_flight(lines) == {"2"} and in_flight(lines + ["10:00:03 Error · request 2 · runtime_unavailable"]) == set()
          and in_flight(lines + ["10:00:09 Ready · omlx/x · context 256K"]) == set())
    log(event="result", tool_rev=TOOL_REV, cmd="selftest", verdict="pass" if ok else "fail")
    return 0 if ok else 1


def engine_pid():
    out = subprocess.run(["pgrep", "-f", "splash serve-native"], capture_output=True, text=True).stdout.split()
    return out[0] if out else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=pathlib.Path)
    ap.add_argument("--quiet", type=int, default=20, help="seconds of log silence with requests in flight")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path.home() / ".omlx/logs/stall-samples")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.log or selftest():
        ap.error("--log is required, and the control must pass")
    args.out.mkdir(parents=True, exist_ok=True)
    log(event="phase_start", tool_rev=TOOL_REV, log=args.log.name, quiet_s=args.quiet)
    armed, last_beat = True, time.time()
    while True:
        time.sleep(5)
        try:
            age = time.time() - args.log.stat().st_mtime
            with args.log.open(errors="replace") as f:
                f.seek(max(0, args.log.stat().st_size - 400_000))
                live = in_flight(f.read().splitlines())
        except OSError as e:
            log(event="progress", level="warn", error=str(e)[:80])
            continue
        if age < args.quiet:
            armed = True
        elif armed and live:
            pid = engine_pid()
            path = args.out / time.strftime("engine-%Y%m%d-%H%M%S.sample.txt")
            rc = subprocess.run(["sample", pid, "2", "-file", str(path)], capture_output=True).returncode if pid else -1
            # A long reply is silent in the log too (the first run caught a 947-token reply): most samples are of
            # a healthy engine. The one that matters is followed by "Engine failed" in the engine log.
            for old in sorted(args.out.glob("engine-*.sample.txt"))[:-20]:
                old.unlink()
            log(event="silent", silent_s=int(age), in_flight=len(live), pid=pid or "none", sample=path, exit=rc)
            armed = False
        if time.time() - last_beat > 600:
            last_beat = time.time()
            log(event="progress", in_flight=len(live), log_age_s=int(age), armed=int(armed))


if __name__ == "__main__":
    sys.exit(main())
