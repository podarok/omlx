#!/usr/bin/env python3
"""Prompt reuse in a Splash log between two times of day: what each request had to prefill.

Reads `HH:MM:SS Done · request N · input A · cached B · ... TTFT Cs` lines. Stdlib only.
Logs logfmt to stdout and ~/.omlx/logs/ec_splash_reuse.log.
"""
import argparse
import pathlib
import re
import statistics
import time

TOOL_REV = "1"
LOG = pathlib.Path.home() / ".omlx/logs/ec_splash_reuse.log"
DONE = re.compile(r"^(\d\d:\d\d:\d\d) Done · request \d+ · input ([\d,]+) · cached ([\d,]+) · output ([\d,]+).*?TTFT ([\d.]+)s")


def log(**kv):
    line = "ts=%s " % time.strftime("%Y-%m-%dT%H:%M:%S") + " ".join("%s=%s" % (k, v) for k, v in kv.items())
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def parse(line):
    m = DONE.match(line)
    if not m:
        return None
    n = lambda s: int(s.replace(",", ""))
    return m.group(1), n(m.group(2)), n(m.group(3)), n(m.group(4)), float(m.group(5))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", required=True, type=pathlib.Path)
    ap.add_argument("--window", action="append", required=True, help="label=HH:MM:SS-HH:MM:SS, repeatable")
    ap.add_argument("--min-input", type=int, default=2000, help="skip short requests (titles, probes)")
    args = ap.parse_args()
    log(event="phase_start", tool_rev=TOOL_REV, log=args.log.name)
    want = ("15:27:01", 48147, 48128, 211, 0.1)
    if parse("15:27:01 Done · request 548 · input 48,147 · cached 48,128 · output 211 · TTFT 0.1s · 30.7 tok/s") != want:
        log(event="result", tool_rev=TOOL_REV, verdict="INVALID(control failed)")
        raise SystemExit(1)
    rows = [r for r in map(parse, args.log.read_text(errors="replace").splitlines()) if r]
    for spec in args.window:
        label, span = spec.split("=")
        a, b = span.split("-")
        sel = [r for r in rows if a <= r[0] <= b and r[1] >= args.min_input]
        if not sel:
            log(event="window", label=label, requests=0)
            continue
        fresh = [r[1] - r[2] for r in sel]
        ttft = [r[4] for r in sel]
        log(event="window", label=label, span=span, requests=len(sel),
            input_median=int(statistics.median(r[1] for r in sel)),
            fresh_median=int(statistics.median(fresh)), fresh_mean=int(statistics.mean(fresh)),
            fresh_le_64=round(sum(f <= 64 for f in fresh) / len(sel), 3),
            cached_share=round(sum(r[2] for r in sel) / sum(r[1] for r in sel), 4),
            ttft_median_s=statistics.median(ttft), ttft_mean_s=round(statistics.mean(ttft), 2))
    log(event="result", tool_rev=TOOL_REV, verdict="ok", done_lines=len(rows))


if __name__ == "__main__":
    main()
