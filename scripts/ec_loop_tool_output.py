#!/usr/bin/env python3
"""Which tool calls of an opencode loop put the most text into the model's context.

Reads a `watch_loop_opencode.log` (the text `opencode run` prints): a call is a line `$ command`, `→ Read path`,
`✱ Grep …` and the like; its output is every line up to the next `> agent · model` marker. Calls are grouped by
their first words; sizes are characters (about 4 a token for English, fewer for Cyrillic).

  ec_loop_tool_output.py --log <watch log> [--tail-lines 20000] [--top 12] [--min-chars 8000]

Log (logfmt): ~/.omlx/logs/ec_loop_tool_output.log
"""
import argparse
import pathlib
import re
import sys
import time

TOOL_REV = "1"
LOG = pathlib.Path.home() / ".omlx/logs/ec_loop_tool_output.log"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
MARK = re.compile(r"^> [\w-]+ · ")
CALL = re.compile(r"^(\$|→|✱|←|⚙|✗|✓) +(.*)")


def log(**kv):
    line = "ts=" + time.strftime("%Y-%m-%dT%H:%M:%S") + " " + " ".join(f"{k}={v}" for k, v in kv.items())
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")
    print(line)


def key_of(kind, text):
    words = text.split()
    if kind != "$":
        return f"{kind} {words[0] if words else ''}"
    if words[:1] == ["python3"] and len(words) > 2:
        return " ".join(["python3", words[1].split("/")[-1], words[2]])
    return " ".join(words[:2])


def calls(lines):
    """(key, full first line, output chars) for every call."""
    out, cur = [], None
    for raw in lines:
        line = ANSI.sub("", raw)
        m = CALL.match(line)
        if m:
            if cur:
                out.append(tuple(cur))
            cur = [key_of(m.group(1), m.group(2)), line[:160], 0]
        elif MARK.match(line) or line.startswith("=== ["):
            if cur:
                out.append(tuple(cur))
            cur = None
        elif cur:
            cur[2] += len(line) + 1
    if cur:
        out.append(tuple(cur))
    return out


def control():
    probe = ["> queue-loop · m", "$ python3 tools/funders/funders.py page https://a.example", "x" * 99, "y" * 99,
             "> queue-loop · m", "\x1b[0m→ \x1b[0mRead queue/README.md", "z" * 49, "> queue-loop · m"]
    return calls(probe) == [("python3 funders.py page", "$ python3 tools/funders/funders.py page https://a.example", 200),
                            ("→ Read", "→ Read queue/README.md", 50)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, type=pathlib.Path)
    ap.add_argument("--tail-lines", type=int, default=20000)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--min-chars", type=int, default=8000, help="a call's output counts as large from here")
    args = ap.parse_args()
    log(event="phase_start", tool_rev=TOOL_REV, log=args.log)
    if not control():
        log(event="result", tool_rev=TOOL_REV, verdict="INVALID(control failed)")
        return 1
    found = calls(args.log.read_text(errors="replace").splitlines()[-args.tail_lines:])
    # A Read prints no content to the log: take the file's size on disk now (whole-file reads only).
    root = args.log.parent
    for i, (key, first, size) in enumerate(found):
        m = re.match(r"→ Read (\S+)", first)
        if m and "[offset" not in first and "limit=" not in first and (root / m.group(1)).is_file():
            found[i] = (key, first, (root / m.group(1)).stat().st_size)
    total = sum(c[2] for c in found)
    groups = {}
    for key, _, size in found:
        g = groups.setdefault(key, [0, 0, 0, 0])
        g[0] += 1
        g[1] += size
        g[2] = max(g[2], size)
        g[3] += size >= args.min_chars
    for key, (n, chars, biggest, large) in sorted(groups.items(), key=lambda kv: -kv[1][1])[:args.top]:
        log(event="group", key='"' + key + '"', calls=n, chars=chars, share=round(chars / max(total, 1), 3),
            largest=biggest, large_calls=large)
    for key, first, size in sorted(found, key=lambda c: -c[2])[:5]:
        log(event="largest", chars=size, call='"' + first.replace('"', "'") + '"')
    log(event="result", tool_rev=TOOL_REV, verdict="ok", calls=len(found), chars=total,
        large_calls=sum(c[2] >= args.min_chars for c in found),
        large_share=round(sum(c[2] for c in found if c[2] >= args.min_chars) / max(total, 1), 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
