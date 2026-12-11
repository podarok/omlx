#!/usr/bin/env python3
"""Generation speed of the unattended queue loops, from opencode's own records of every model step.

  ec_loop_speed.py [--since "2026-12-10 00:00"] [--until "2026-12-11 00:00"] [--db ~/.local/share/opencode/opencode.db]

One row per queue (session directory) and local hour: steps, output and reasoning tokens, reasoning share, generation
speed (output+reasoning over firstToken..streamed), mean wait for the first token, mean context (input + cache read).
Prints logfmt lines to stderr and to ~/.omlx-ec/logs/ec_loop_speed.log, a TSV to stdout. Reads the database
read-only. A control on an in-memory database with known rows runs first; if it fails, the numbers are not results
(exit 1). Stdlib only.
"""

import argparse
import json
import sqlite3
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path

TOOL_REV = "1"
LOG = Path.home() / ".omlx-ec" / "logs" / "ec_loop_speed.log"
QUERY = """select s.directory, m.data, m.id from session_message m join session_v2 s on s.id = m.session_id
           where m.type = 'assistant' and m.time_created >= ? and m.time_created < ?"""
# Reasoning text of the same steps: how repetitive it is (zlib size / raw size; lower = more repeated text).
PARTS = """select p.message_id, p.data from session_part p where p.type = 'reasoning'
           and p.time_created >= ? and p.time_created < ?"""


def log(event, **kv):
    line = f"ts={datetime.now().isoformat(timespec='seconds')} event={event} " + " ".join(
        f"{k}={json.dumps(v) if isinstance(v, str) and ' ' in v else v}" for k, v in kv.items())
    print(line, file=sys.stderr)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def queue_of(directory):
    return Path(directory).name.split("-lane-")[0]


def aggregate(con, since_ms, until_ms):
    """{(queue, hour): totals}; only finished steps with a streamed time and at least one token."""
    rows = {}
    text = {}
    for mid, data in con.execute(PARTS, (since_ms, until_ms + 3600_000)):
        text[mid] = text.get(mid, "") + (json.loads(data).get("text") or "")
    for directory, data, mid in con.execute(QUERY, (since_ms, until_ms)):
        d = json.loads(data)
        t, tok = d.get("time", {}), d.get("tokens") or {}
        if not ("firstToken" in t and "streamed" in t and "created" in t):
            continue
        out, rea = tok.get("output", 0), tok.get("reasoning", 0)
        gen_s = (t["streamed"] - t["firstToken"]) / 1000
        if out + rea == 0 or gen_s <= 0:
            continue
        hour = datetime.fromtimestamp(t["created"] / 1000).strftime("%m-%d %H")
        r = rows.setdefault((queue_of(directory), hour),
                            dict(steps=0, out=0, rea=0, gen_s=0.0, ttft_s=0.0, ctx=0, raw=0, packed=0))
        raw = text.get(mid, "").encode()
        if len(raw) >= 2000:  # short texts compress badly whatever they say
            r["raw"] += len(raw)
            r["packed"] += len(zlib.compress(raw, 9))
        r["steps"] += 1
        r["out"] += out
        r["rea"] += rea
        r["gen_s"] += gen_s
        r["ttft_s"] += (t["firstToken"] - t["created"]) / 1000
        r["ctx"] += tok.get("input", 0) + (tok.get("cache") or {}).get("read", 0)
    return rows


def control():
    """Two known steps of one queue in one hour: 300 tokens in 3 s and 100 in 2 s -> 80 tok/s, reasoning 50 %."""
    con = sqlite3.connect(":memory:")
    con.execute("create table session_v2 (id text, directory text)")
    con.execute("create table session_message (id text, session_id text, type text, time_created integer, data text)")
    con.execute("create table session_part (message_id text, type text, time_created integer, data text)")
    con.execute("insert into session_v2 values ('s', '/x/q-lane-process')")
    base = int(datetime(2026, 1, 1, 10, 5).timestamp() * 1000)
    for mid, created, first, streamed, out, rea in (("a", base, base + 1000, base + 4000, 200, 100),
                                                    ("b", base + 9000, base + 9500, base + 11500, 0, 100)):
        con.execute("insert into session_message values (?, 's', 'assistant', ?, ?)", (mid, created, json.dumps(dict(
            time=dict(created=created, firstToken=first, streamed=streamed),
            tokens=dict(input=10, output=out, reasoning=rea, cache=dict(read=990))))))
    con.execute("insert into session_message values ('c', 's', 'assistant', ?, ?)",
                (base, json.dumps(dict(time=dict(created=base)))))
    # one step's reasoning: the same sentence 100 times, which zlib packs to far under a tenth
    con.execute("insert into session_part values ('a', 'reasoning', ?, ?)",
                (base, json.dumps(dict(text="I will read the file again. " * 100))))
    got = aggregate(con, base - 1, base + 60000)
    r = got.get(("q", "01-01 10"))
    ok = len(got) == 1 and r is not None and r["steps"] == 2 and (r["out"] + r["rea"]) / r["gen_s"] == 80 \
        and r["rea"] / (r["out"] + r["rea"]) == 0.5 and r["ctx"] / r["steps"] == 1000 \
        and r["raw"] == 2800 and r["packed"] / r["raw"] < 0.05
    log("control", what="two known steps: 80 tok/s, reasoning 0.5, context 1000, repeated text zlib < 0.05",
        verdict="pass" if ok else "fail")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=datetime.now().strftime("%Y-%m-%d 00:00"))
    ap.add_argument("--until", default="2100-01-01 00:00")
    ap.add_argument("--db", default=str(Path.home() / ".local/share/opencode/opencode.db"))
    a = ap.parse_args()
    log("phase_start", phase="loop_speed", tool_rev=TOOL_REV, since=a.since, until=a.until)
    if not control():
        log("result", tool_rev=TOOL_REV, verdict="control_failed")
        return 1
    ms = lambda s: int(datetime.strptime(s, "%Y-%m-%d %H:%M").timestamp() * 1000)
    t0 = time.time()
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    try:
        rows = aggregate(con, ms(a.since), ms(a.until))
    finally:
        con.close()
    print("queue\thour\tsteps\tout\treasoning\treasoning_share\tgen_tok_s\tttft_s\tavg_ctx_k\treasoning_zlib")
    for (q, h), r in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        tot = r["out"] + r["rea"]
        z = f"{r['packed'] / r['raw']:.3f}" if r["raw"] else "-"
        print(f"{q}\t{h}\t{r['steps']}\t{r['out']}\t{r['rea']}\t{r['rea'] / tot:.2f}\t{tot / r['gen_s']:.1f}"
              f"\t{r['ttft_s'] / r['steps']:.1f}\t{r['ctx'] / r['steps'] / 1000:.0f}\t{z}")
    log("phase_end", phase="loop_speed", seconds=round(time.time() - t0, 1), groups=len(rows))
    log("result", tool_rev=TOOL_REV, verdict="pass", groups=len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
