#!/usr/bin/env python3
"""Memory of the serving Splash engine over time, per build.

Every --every seconds: the serve-native process, its build (the snapshot name in its path),
its physical footprint (vmmap --summary) and the system swap in use (sysctl vm.swapusage).
At the end (--minutes elapsed or Ctrl-C) one result line per build: samples, median, p90, max.
Logs logfmt to stdout and ~/.omlx/logs/ec_engine_memory.log. Stdlib only.

    python3 ec_engine_memory.py --minutes 240 --every 60
"""
import argparse
import pathlib
import re
import signal
import statistics
import subprocess
import time

TOOL_REV = "2"
LOG = pathlib.Path.home() / ".omlx/logs/ec_engine_memory.log"
UNIT = {"K": 1 / 1024, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024}


def log(**kv):
    line = "ts=%s " % time.strftime("%Y-%m-%dT%H:%M:%S") + " ".join("%s=%s" % (k, v) for k, v in kv.items())
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def mib(text):
    """'14.6G' or '980M' or '9572,56M' (uk_UA comma) -> MiB."""
    m = re.match(r"([\d.,]+)\s*([KMGT])", text.strip())
    return float(m.group(1).replace(",", ".")) * UNIT[m.group(2)] if m else None


def footprint(vmmap_text):
    m = re.search(r"^Physical footprint:\s+(\S+)", vmmap_text, re.M)
    return mib(m.group(1)) if m else None


def swap_used(sysctl_text):
    m = re.search(r"used = (\S+)", sysctl_text)
    return mib(m.group(1)) if m else None


def build_of(cmdline):
    m = re.search(r"/var/www/(splash-gemma4-[\w-]+?)/build/splash", cmdline)
    return m.group(1) if m else "unknown"


def engine():
    out = subprocess.run(["pgrep", "-fl", "build/splash serve-native"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        pid, _, cmd = line.partition(" ")
        return int(pid), build_of(cmd)
    return None, None


def control():
    vm = "Physical footprint:         14.6G\nPhysical footprint (peak):  14.7G\n"
    sw = "total = 10240,00M  used = 9572,56M  free = 667,44M  (encrypted)"
    ok = (abs(footprint(vm) - 14950.4) < 0.1 and abs(swap_used(sw) - 9572.56) < 0.01 and mib("980M") == 980.0
          and build_of("/var/www/splash-gemma4-next12kv-snap/build/splash serve-native M") == "splash-gemma4-next12kv-snap")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=240)
    ap.add_argument("--every", type=float, default=60)
    args = ap.parse_args()
    log(event="phase_start", tool_rev=TOOL_REV, minutes=args.minutes, every=args.every)
    if not control():
        log(event="result", tool_rev=TOOL_REV, verdict="INVALID(control failed)")
        raise SystemExit(1)
    by = {}
    end = time.time() + 60 * args.minutes
    n = 0
    # a background job of a non-interactive shell ignores SIGINT, so the A/B tool stops us with SIGTERM
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        while time.time() < end:
            pid, build = engine()
            if pid:
                vm = subprocess.run(["vmmap", "--summary", str(pid)], capture_output=True, text=True).stdout
                sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
                fp, su = footprint(vm), swap_used(sw)
                if fp is not None:
                    by.setdefault(build, []).append((fp, su))
                    n += 1
                    log(event="sample", build=build, pid=pid, footprint_mib=round(fp), swap_used_mib=round(su or 0))
            else:
                log(event="sample", build="none")
            log(event="progress", samples=n, left_min=round((end - time.time()) / 60, 1))
            time.sleep(args.every)
    except KeyboardInterrupt:
        pass
    for build, xs in sorted(by.items()):
        fp = sorted(x[0] for x in xs)
        su = sorted(x[1] or 0 for x in xs)
        log(event="result", tool_rev=TOOL_REV, verdict="ok", build=build, samples=len(xs),
            footprint_median_mib=round(statistics.median(fp)), footprint_p90_mib=round(fp[int(0.9 * (len(fp) - 1))]),
            footprint_max_mib=round(fp[-1]), swap_median_mib=round(statistics.median(su)), swap_max_mib=round(su[-1]))
    log(event="phase_end", tool_rev=TOOL_REV, samples=n)


if __name__ == "__main__":
    main()
