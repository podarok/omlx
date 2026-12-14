#!/usr/bin/env python3
"""Probe how much a server gains from context repeats: verbatim repeat, a rename edit, free prose.

Control: the verbatim repeat must equal its source text, or the numbers are not results.
Logs logfmt to ~/.omlx/logs/ec_lookup_probe.log.
"""
import argparse
import json
import pathlib
import re
import time
import urllib.request

TOOL_REV = "3"
SPLASH_LOG = pathlib.Path.home() / ".omlx/logs/splash/omlx--gemma-4-26B-A4B-it-oQ3e-mtp-ee746c06.log"
DONE_RE = re.compile(r"Done · request (\d+) · input ([\d,]+) · cached [\d,]+ · output ([\d,]+) .*· ([\d.]+) tok/cycle")
MTP_RE = re.compile(r"MTP · request (\d+) · drafted ([\d,]+)(?: \(narrow head ([\d,]+), full ([\d,]+)\))? · verified [\d,]+ · "
                    r"accepted ([\d,]+) .*not drafted ([\d,]+) \(lookup chain (\d[\d,]*\d|\d)")
UK_PROSE = "Поясни українською приблизно 300 словами, як гібридний інвертор з акумулятором живить будинок під час відключень."
UK_SUMMARY = "Перекажи українською цей текст своїми словами приблизно 300 словами, без списків:\n\n"


def splash_counters(prompt_n, out_n, since):
    """The Splash log's Done and MTP lines of the request with this input and output, written after `since`."""
    num = lambda s: int(s.replace(",", "")) if s else 0
    lines = SPLASH_LOG.read_text(errors="replace").splitlines()[-4000:]
    t0 = time.strftime("%H:%M:%S", time.localtime(since))
    for ln in reversed(lines):
        m = DONE_RE.search(ln)
        if m and ln[:8] >= t0 and num(m.group(2)) == prompt_n and num(m.group(3)) == out_n:
            req, got = m.group(1), {"splash_tok_per_cycle": float(m.group(4))}
            for l2 in reversed(lines):
                k = MTP_RE.search(l2)
                if k and k.group(1) == req and l2[:8] >= t0:
                    got.update(drafted=num(k.group(2)), narrow=num(k.group(3)), full=num(k.group(4)),
                               accepted=num(k.group(5)), not_drafted=num(k.group(6)), lookup=num(k.group(7)))
                    break
            return got
    return {"splash_tok_per_cycle": None}
LOG = pathlib.Path.home() / ".omlx/logs/ec_lookup_probe.log"
KEYS = ("prompt_n", "predicted_n", "predicted_per_second", "draft_n", "draft_n_accepted", "out_tokens", "wall_s", "wall_tok_s")
EXTRA = ("splash_tok_per_cycle", "drafted", "narrow", "full", "accepted", "not_drafted", "lookup")


def log(**kv):
    line = "ts=%s %s" % (time.strftime("%Y-%m-%dT%H:%M:%S"), " ".join("%s=%s" % i for i in kv.items()))
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def ask(args, msg, n):
    body = {"model": args.model, "temperature": 0, "max_tokens": n, "messages": [{"role": "user", "content": msg}]}
    headers = {"Content-Type": "application/json"}
    if args.base_path:  # an oMLX server wants its key; it is read here and never printed
        key = json.loads((pathlib.Path(args.base_path).expanduser() / "settings.json").read_text())["auth"]["api_key"]
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % args.port, json.dumps(body).encode(), headers)
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=600))
    wall = time.time() - t0
    t = dict(d.get("timings") or {})
    u = d.get("usage") or {}
    # wall_tok_s includes prompt reading: the only rate a server without timings gives
    t.update(wall_s=round(wall, 2), out_tokens=u.get("completion_tokens"), wall_tok_s=round((u.get("completion_tokens") or 0) / wall, 1))
    if args.splash_counters:  # second method: the engine's own tok/cycle and drafter counters for this request
        time.sleep(1)
        t.update(splash_counters(u.get("prompt_tokens"), u.get("completion_tokens"), t0))
    return d["choices"][0]["message"]["content"] or "", t


def fenced(out):
    body = out.strip().strip("`").strip()
    return body.split("\n", 1)[1] if body.startswith(("cpp", "c++")) else body


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--source", required=True, help="text file to repeat and edit")
    p.add_argument("--lines", default="60:140", help="first:last lines of the source to use")
    p.add_argument("--base-path", help="oMLX base directory, for its API key")
    p.add_argument("--context", help="file whose text is put before every task, to probe at long context")
    p.add_argument("--context-chars", type=int, default=0)
    p.add_argument("--uk-source", help="Ukrainian text file: adds uk_prose (no context) and uk_summary (this text) phases")
    p.add_argument("--uk-only", action="store_true", help="only the Ukrainian phases (with their own control)")
    p.add_argument("--splash-counters", action="store_true", help="also read tok/cycle and drafter counters from the Splash log")
    args = p.parse_args()
    if args.splash_counters:
        # Control: the parsers read known lines to known numbers.
        d = DONE_RE.search("08:18:53 Done · request 498 · input 12,339 · cached 12,320 · output 242 · tools 10·6f377e00 · TTFT 0.1s · 64.6 tok/s · 2.9 tok/cycle")
        m = MTP_RE.search("MTP · request 395 · drafted 3 (narrow head 1, full 2) · verified 3 · accepted 8 (by depth 3/3/2/0) · not drafted 12 (lookup chain 12, no rows 0)")
        if not d or d.groups() != ("498", "12,339", "242", "2.9") or not m or m.groups() != ("395", "3", "1", "2", "8", "12", "12"):
            log(event="result", label=args.label, tool_rev=TOOL_REV, verdict="INVALID(splash parser control)")
            raise SystemExit(1)
    if args.uk_source:
        uk = "\n".join(pathlib.Path(args.uk_source).read_text(errors="replace").splitlines()[:60])
        log(event="phase_start", label=args.label, tool_rev=TOOL_REV, uk_chars=len(uk))
        out, t = ask(args, UK_PROSE, 600)
        # Control: the reply is Ukrainian (Cyrillic letters dominate) and has no Russian-only letters.
        letters = [c for c in out if c.isalpha()]
        cyr = sum("Ѐ" <= c <= "ӿ" for c in letters) / max(len(letters), 1)
        uk_ok = cyr > 0.8 and not set("ыэъё") & set(out.lower())
        log(event="phase_end", label=args.label, phase="uk_prose", uk_ok=uk_ok, cyrillic=round(cyr, 3), **{k: t.get(k) for k in KEYS + EXTRA})
        out, t = ask(args, UK_SUMMARY + uk, 600)
        log(event="phase_end", label=args.label, phase="uk_summary", **{k: t.get(k) for k in KEYS + EXTRA})
        if args.uk_only:
            log(event="result", label=args.label, tool_rev=TOOL_REV, uk_ok=uk_ok)
            return
    if args.context:
        lead = pathlib.Path(args.context).read_text(errors="replace")[: args.context_chars]
        plain = ask
        globals()["ask"] = lambda a, msg, n: plain(a, "Reference material, do not act on it:\n\n" + lead + "\n\n---\n\n" + msg, n)
    a, b = (int(x) for x in args.lines.split(":"))
    text = "\n".join(pathlib.Path(args.source).read_text().splitlines()[a - 1 : b])
    log(event="phase_start", label=args.label, tool_rev=TOOL_REV, chars=len(text))
    out, t = ask(args, "Repeat the following code exactly, verbatim, inside one ``` block, with no comments of your own:\n\n" + text, 2500)
    control_ok = fenced(out).strip() == text.strip()
    log(event="phase_end", label=args.label, phase="repeat", control_ok=control_ok, **{k: t.get(k) for k in KEYS})
    out, t = ask(args, "Explain in about 300 words why the sky is blue.", 500)
    log(event="phase_end", label=args.label, phase="prose", **{k: t.get(k) for k in KEYS})
    out, t = ask(
        args,
        "In the code below rename the struct field `bytesPerSecond` to `rate` everywhere and output the full updated code "
        "in one ``` block, nothing else:\n\n" + text,
        2500,
    )
    log(event="phase_end", label=args.label, phase="rename", left=out.count("bytesPerSecond"), **{k: t.get(k) for k in KEYS})
    log(event="result", label=args.label, tool_rev=TOOL_REV, control_ok=control_ok)


if __name__ == "__main__":
    main()
