#!/usr/bin/env python3
"""Probe how much a server gains from context repeats: verbatim repeat, a rename edit, free prose.

Control: the verbatim repeat must equal its source text, or the numbers are not results.
Logs logfmt to ~/.omlx/logs/ec_lookup_probe.log.
"""
import argparse
import json
import pathlib
import time
import urllib.request

TOOL_REV = "2"
LOG = pathlib.Path.home() / ".omlx/logs/ec_lookup_probe.log"
KEYS = ("prompt_n", "predicted_n", "predicted_per_second", "draft_n", "draft_n_accepted", "out_tokens", "wall_s", "wall_tok_s")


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
    args = p.parse_args()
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
