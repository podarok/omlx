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

TOOL_REV = "4"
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


TPS = re.compile(r"^(\d\d:\d\d:\d\d) Done · .* output ([\d,]+) · .*? ([\d.]+) tok/s")
STARTED = re.compile(r"^(\d\d:\d\d:\d\d) Started · request \d+ · input ([\d,]+) · cached ([\d,]+) · reuse ended: (.*?) · ")
PAST = re.compile(r"KV matched ([\d,]+) tokens past the last state")


def reuse_ends(lines, a, b, min_input):
    """Why reuse ended, and how far cached KV reached past the state a request resumed at."""
    n = lambda s: int(s.replace(",", ""))
    reasons, past, fresh = {}, [], 0
    for line in lines:
        m = STARTED.match(line)
        if not m or not (a <= m.group(1) <= b) or n(m.group(2)) < min_input:
            continue
        fresh += n(m.group(2)) - n(m.group(3))
        p = PAST.search(m.group(4))
        key = "kv_past_state" if p else re.sub(r"[\d,]+", "N", m.group(4)).replace(" ", "_")
        reasons[key] = reasons.get(key, 0) + 1
        if p:
            past.append(n(p.group(1)))
    return reasons, sorted(past), fresh


def head_rereads(lines, a, b, head_max=8000, lo=3000, hi=16000):
    """Requests early in a conversation that resumed at the shared head and read a prompt-sized part anew."""
    n = lambda s: int(s.replace(",", ""))
    hits = [n(m.group(2)) - n(m.group(3)) for m in map(STARTED.match, lines)
            if m and a <= m.group(1) <= b and n(m.group(3)) <= head_max and n(m.group(2)) <= hi
            and n(m.group(2)) - n(m.group(3)) >= lo]
    return len(hits), sum(hits)


MTP = re.compile(r"^(\d\d:\d\d:\d\d) MTP · request \d+ · drafted ([\d,]+) · verified ([\d,]+) · accepted ([\d,]+) "
                 r"\(by depth ([\d/]+)\) · replaced ([\d,]+) · not drafted ([\d,]+).*drafter ([\d.]+) ms")
DECODE = re.compile(r"^(\d\d:\d\d:\d\d) Done · .* output ([\d,]+) · .* ([\d.]+) tok/s · ([\d.]+) tok/cycle")
ERR = re.compile(r"^(\d\d:\d\d:\d\d) (?:Error · (?:request \d+ · )?|Engine failed)(.*)")


def errors(lines, a, b):
    """Error and Engine failed lines of a window, counted by kind (numbers folded to N)."""
    kinds = {}
    for m in map(ERR.search, lines):
        if m and a <= m.group(1) <= b:
            k = re.sub(r"\d+", "N", m.group(2).strip())[:70] or "engine_failed"
            kinds[k] = kinds.get(k, 0) + 1
    return kinds


def mtp(lines, a, b):
    """The drafter's counters summed over a window, and the decode time and cycles of the same window."""
    n = lambda s: int(s.replace(",", ""))
    out = {"requests": 0, "drafted": 0, "verified": 0, "accepted": 0, "replaced": 0, "not_drafted": 0,
           "drafter_s": 0.0, "by_depth": [], "decode_s": 0.0, "cycles": 0.0, "output": 0}
    for line in lines:
        if (m := MTP.match(line)) and a <= m.group(1) <= b:
            out["requests"] += 1
            for key, g in (("drafted", 2), ("verified", 3), ("accepted", 4), ("replaced", 6), ("not_drafted", 7)):
                out[key] += n(m.group(g))
            depth = [int(x) for x in m.group(5).split("/")]
            out["by_depth"] = [x + y for x, y in zip(out["by_depth"] or [0] * len(depth), depth)]
            out["drafter_s"] += float(m.group(8)) / 1000
        elif (m := DECODE.match(line)) and a <= m.group(1) <= b and float(m.group(3)) > 0:
            out["output"] += n(m.group(2))
            out["decode_s"] += n(m.group(2)) / float(m.group(3))
            out["cycles"] += n(m.group(2)) / float(m.group(4))
    return out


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
    lines = args.log.read_text(errors="replace").splitlines()
    probe = ["10:00:00 Started · request 2 · input 8,978 · cached 8,672 · reuse ended: KV matched 1,032 tokens past the last state · effort absent"]
    if reuse_ends(probe, "00:00:00", "23:59:59", 0) != ({"kv_past_state": 1}, [1032], 306):
        log(event="result", tool_rev=TOOL_REV, verdict="INVALID(control failed)")
        raise SystemExit(1)
    probe = ["10:00:00 Started · request 3 · input 11,020 · cached 7,200 · reuse ended: prompt parts from the cache at 7,200 · effort low",
             "10:00:05 Started · request 4 · input 11,300 · cached 11,008 · reuse ended: prompt parts from the cache at 11,008 · effort low"]
    if head_rereads(probe, "00:00:00", "23:59:59") != (1, 3820):
        log(event="result", tool_rev=TOOL_REV, verdict="INVALID(control failed)")
        raise SystemExit(1)
    probe = ["10:00:01 MTP · request 9 · drafted 86 · verified 40 · accepted 57 (by depth 27/18/12/0) · replaced 46 · "
             "not drafted 0 (constrained prefill 0, first cycle 0, other 0) · drafter 1021.9 ms, 11.88 ms/chain",
             "10:00:02 Done · request 9 · input 9 · cached 0 · output 200 · tools 1 · TTFT 0.1s · 40.0 tok/s · 2.5 tok/cycle"]
    got = mtp(probe, "00:00:00", "23:59:59")
    if (got["accepted"], got["by_depth"], round(got["drafter_s"], 1), got["decode_s"], got["cycles"]) != (57, [27, 18, 12, 0], 1.0, 5.0, 80.0):
        log(event="result", tool_rev=TOOL_REV, verdict="INVALID(control failed)")
        raise SystemExit(1)
    probe = ["10:00:00 Error · request 7 · target logits had no selectable token: 3 NaN", "10:00:01 Engine failed",
             "10:00:02 Error · request 8 · target logits had no selectable token: 5 NaN", "10:00:03 Done · request 9"]
    if errors(probe, "00:00:00", "23:59:59") != {"target logits had no selectable token: N NaN": 2, "engine_failed": 1}:
        log(event="result", tool_rev=TOOL_REV, verdict="INVALID(control failed)")
        raise SystemExit(1)
    rows = [r for r in map(parse, lines) if r]
    for spec in args.window:
        label, span = spec.split("=")
        a, b = span.split("-")
        kinds = errors(lines, a, b)
        log(event="errors", label=label, total=sum(kinds.values()),
            kinds="|".join(f"{k}={v}" for k, v in sorted(kinds.items())) or "none")
        d = mtp(lines, a, b)
        if d["requests"]:
            log(event="mtp", label=label, requests=d["requests"], drafted=d["drafted"], verified=d["verified"],
                accepted=d["accepted"], by_depth="/".join(map(str, d["by_depth"])), replaced=d["replaced"],
                not_drafted=d["not_drafted"], drafter_s=round(d["drafter_s"]), decode_s=round(d["decode_s"]),
                drafter_share=round(d["drafter_s"] / max(d["decode_s"], 1), 3), output=d["output"],
                cycles=round(d["cycles"]), tok_per_cycle=round(d["output"] / max(d["cycles"], 1), 2),
                ms_per_cycle=round(1000 * d["decode_s"] / max(d["cycles"], 1), 1),
                accepted_per_chain=round(d["accepted"] / max(d["drafted"], 1), 2))
        reasons, past, fresh = reuse_ends(lines, a, b, args.min_input)
        hr_n, hr_tokens = head_rereads(lines, a, b)
        log(event="head_reread", label=label, requests=hr_n, tokens=hr_tokens,
            share_of_fresh=round(hr_tokens / max(fresh, 1), 3))
        big = [int(m.group(2).replace(",", "")) - int(m.group(3).replace(",", "")) for m in map(STARTED.match, lines)
               if m and a <= m.group(1) <= b and int(m.group(3).replace(",", "")) > 8000]
        big = [f for f in big if f > 4096]
        log(event="big_append", label=label, requests=len(big), tokens=sum(big),
            share_of_fresh=round(sum(big) / max(fresh, 1), 3), largest=max(big, default=0))
        if past:
            q = lambda f: past[min(len(past) - 1, int(f * len(past)))]
            log(event="reuse_end", label=label, started=sum(reasons.values()), fresh_tokens=fresh,
                past_requests=len(past), past_sum=sum(past), past_share_of_fresh=round(sum(past) / max(fresh, 1), 3),
                past_median=q(0.5), past_p90=q(0.9), past_max=past[-1],
                past_le_32=sum(p <= 32 for p in past), past_gt_256=sum(p > 256 for p in past),
                **{"n_" + k: v for k, v in sorted(reasons.items())})
        sel = [r for r in rows if a <= r[0] <= b and r[1] >= args.min_input]
        if not sel:
            log(event="window", label=label, requests=0)
            continue
        fresh = [r[1] - r[2] for r in sel]
        ttft = [r[4] for r in sel]
        tps = sorted(float(m.group(3)) for m in map(TPS.search, lines)
                     if m and a <= m.group(1) <= b and int(m.group(2).replace(",", "")) >= 100)
        if tps:
            log(event="speed", label=label, requests_out_ge_100=len(tps), tps_median=tps[len(tps) // 2],
                tps_p10=tps[len(tps) // 10], tps_p90=tps[len(tps) * 9 // 10], output_tokens=sum(r[3] for r in sel))
        log(event="window", label=label, span=span, requests=len(sel),
            input_median=int(statistics.median(r[1] for r in sel)),
            fresh_median=int(statistics.median(fresh)), fresh_mean=int(statistics.mean(fresh)),
            fresh_le_64=round(sum(f <= 64 for f in fresh) / len(sel), 3),
            cached_share=round(sum(r[2] for r in sel) / sum(r[1] for r in sel), 4),
            ttft_median_s=statistics.median(ttft), ttft_mean_s=round(statistics.mean(ttft), 2))
    log(event="result", tool_rev=TOOL_REV, verdict="ok", done_lines=len(rows))


if __name__ == "__main__":
    main()
