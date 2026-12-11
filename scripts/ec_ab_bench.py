#!/usr/bin/env python3
"""A/B probe of one oMLX server: the same fixed requests, timing from the client side.

  ec_ab_bench.py --base-path DIR --port N --model NAME --label stock|fork [--chars 110000]

Prints logfmt lines to stderr and to <base-path>/logs/ec_ab_bench.log, one JSON summary to stdout.
Requests (temperature 0, one at a time): control, cold long prompt, same prefix with another question (prefix
cache), the first turn resent with its reply (reply resume), plain generation, one tool call.
The control must answer OK; if it does not, the numbers are not results (exit 1). Stdlib only.
"""

import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

TOOL_REV = "5"
REPO = Path(__file__).resolve().parents[1]
TOOL = {"type": "function", "function": {
    "name": "page", "description": "Read one public web page as plain text.",
    "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}}


def find_key(node):
    """First non-empty api key anywhere in the settings tree (never printed)."""
    if isinstance(node, dict):
        for k, v in node.items():
            if "api_key" in k and isinstance(v, str) and v:
                return v
            found = find_key(v)
            if found:
                return found
    elif isinstance(node, list):
        for v in node:
            found = find_key(v)
            if found:
                return found
    return None


def long_text(chars):
    """Deterministic public text: the repo's own docs in sorted order, then its Python sources when the docs run out."""
    out, size = [], 0
    for f in sorted(REPO.glob("docs/**/*.md")) + sorted(REPO.glob("*.md")):
        t = f.read_text(errors="replace")
        out.append(t)
        size += len(t)
        if size >= chars:
            break
    if size < chars:
        out.append(code_text(0, chars - size))
    return "\n\n".join(out)[:chars]


def code_text(start, chars):
    """Deterministic non-repeating text for the long mode: the repo's own Python sources, in sorted order."""
    out, size = [], 0
    for f in sorted((REPO / "omlx").rglob("*.py")):
        t = f.read_text(errors="replace")
        out.append(t)
        size += len(t)
        if size >= start + chars:
            break
    return "\n\n".join(out)[start:start + chars]


class Probe:
    def __init__(self, args):
        self.args = args
        base = Path(args.base_path)
        self.key = find_key(json.loads((base / "settings.json").read_text()))
        self.log_file = base / "logs" / "ec_ab_bench.log"
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.rows = {}

    def log(self, event, **kv):
        line = f"ts={time.strftime('%Y-%m-%dT%H:%M:%S')} event={event} label={self.args.label} " + " ".join(
            f"{k}={json.dumps(v) if isinstance(v, str) and ' ' in v else v}" for k, v in kv.items())
        print(line, file=sys.stderr, flush=True)
        with self.log_file.open("a") as fh:
            fh.write(line + "\n")

    def chat(self, name, messages, max_tokens, tools=None):
        body = {"model": self.args.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                "stream": True, "stream_options": {"include_usage": True}}
        if tools:
            body["tools"] = tools
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(f"http://127.0.0.1:{self.args.port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers)
        self.log("phase_start", phase=name, tool_rev=TOOL_REV)
        t0, first, text, calls, usage, last = time.time(), None, [], [], {}, time.time()
        with urllib.request.urlopen(req, timeout=1800) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                ev = json.loads(line[5:])
                usage = ev.get("usage") or usage
                for ch in ev.get("choices", []):
                    d = ch.get("delta", {})
                    if first is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                        first = time.time() - t0
                    text.append(d.get("content") or "")
                    calls += [c.get("function", {}).get("name") for c in d.get("tool_calls") or []]
                if time.time() - last > 10:
                    last = time.time()
                    self.log("progress", phase=name, seconds=round(last - t0), chars=sum(map(len, text)))
        total = time.time() - t0
        first = total if first is None else first
        out = usage.get("completion_tokens", 0)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        row = dict(prompt_tokens=usage.get("prompt_tokens"), cached_tokens=cached, out_tokens=out,
                   first_token_s=round(first, 2), total_s=round(total, 2),
                   gen_tok_s=round(out / (total - first), 1) if out and total > first else None,
                   tool_calls=[c for c in calls if c])
        self.rows[name] = row
        self.log("phase_end", phase=name, **{k: v for k, v in row.items() if k != "tool_calls"}, calls=len([c for c in calls if c]))
        return "".join(text)

    def pair(self, name, a, b, max_tokens):
        """Two requests at once, as the two loops send them: rows <name>_a and <name>_b."""
        ts = [threading.Thread(target=self.chat, args=(f"{name}_{k}", m, max_tokens)) for k, m in (("a", a), ("b", b))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

    def run_streams(self, sys_msg, control_ok):
        """Streams mode: --streams N different prompts of --chars each, prefilled together, then generation with
        1, 2, … N of them at once (rows gen<k>_<i>): the total tok/s by number of streams."""
        n, c = self.args.streams, self.args.chars
        docs = [code_text(i * c, c) for i in range(n)]
        ask = lambda doc, q: [sys_msg, {"role": "user", "content": doc + "\n\nQuestion: " + q}]

        def group(name, k, q, max_tokens):
            ts = [threading.Thread(target=self.chat, args=(f"{name}_{i}", ask(docs[i], q), max_tokens)) for i in range(k)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()

        group("prefill", n, "name three modules of the code above.", 100)
        for k in range(1, n + 1):
            group(f"gen{k}", k, f"explain in 300 words what the code above does, attempt {k}.", 600)
            rows = [self.rows[f"gen{k}_{i}"] for i in range(k)]
            self.log("streams", streams=k, total_tok_s=round(sum(r["gen_tok_s"] or 0 for r in rows), 1),
                     per_stream=round(sum(r["gen_tok_s"] or 0 for r in rows) / k, 1),
                     first_token_s=max(r["first_token_s"] for r in rows))
        self.log("result", tool_rev=TOOL_REV, control_ok=control_ok, mode="streams")
        print(json.dumps(dict(label=self.args.label, tool_rev=TOOL_REV, control_ok=control_ok, rows=self.rows), indent=1))
        return 0 if control_ok else 1

    def run_long(self, sys_msg, control_ok):
        """Long mode: a cold prefill of --long-chars (about 145K tokens), then two streams at once, one of them
        grown to twice that (about 290K tokens), first with their prefill, then generation only."""
        n = self.args.long_chars
        ask = lambda doc, q: [sys_msg, {"role": "user", "content": doc + "\n\nQuestion: " + q}]
        a1, a2, b = code_text(0, n), code_text(0, 2 * n), code_text(3 * n, n)
        self.chat("prefill_1x", ask(a1, "name three modules of the code above."), 200)
        self.chat("gen_1x", ask(a1, "explain in 300 words what the code above does."), 600)
        self.pair("two_prefill", ask(a2, "name three modules of the code above."),
                  ask(b, "name three modules of the code above."), 200)
        self.pair("two_gen", ask(a2, "explain in 300 words what the code above does."),
                  ask(b, "explain in 300 words what the code above does."), 600)
        self.log("result", tool_rev=TOOL_REV, control_ok=control_ok, mode="long")
        print(json.dumps(dict(label=self.args.label, tool_rev=TOOL_REV, control_ok=control_ok, rows=self.rows), indent=1))
        return 0 if control_ok else 1

    def run(self):
        sys_msg = {"role": "system", "content": "You answer briefly and exactly."}
        answer = self.chat("control", [sys_msg, {"role": "user", "content": "Reply with exactly: OK"}], 400)
        control_ok = "OK" in answer
        self.log("gate", control="answers OK", passed=control_ok)
        if self.args.long_chars:
            return self.run_long(sys_msg, control_ok)
        if self.args.streams:
            return self.run_streams(sys_msg, control_ok)
        doc = long_text(self.args.chars)
        first_q = [sys_msg, {"role": "user", "content": doc + "\n\nQuestion: name three topics of the text above."}]
        reply = self.chat("cold_long", first_q, 500)
        self.chat("prefix_hit", [sys_msg, {"role": "user", "content": doc + "\n\nQuestion: what product is it about?"}], 300)
        self.chat("reply_resume", first_q + [{"role": "assistant", "content": reply},
                                             {"role": "user", "content": "Now name one more topic."}], 300)
        self.chat("long_ctx_generation", [sys_msg, {"role": "user", "content": doc + "\n\nQuestion: summarise the text above in 400 words."}], 900)
        self.chat("generation", [sys_msg, {"role": "user", "content": "Write 400 words about how a lead-acid battery ages."}], 900)
        self.chat("tool_call", [sys_msg, {"role": "user", "content": "Read https://example.org/ with the tool."}], 600, [TOOL])
        self.log("result", tool_rev=TOOL_REV, control_ok=control_ok,
                 tool_call_ok=self.rows["tool_call"]["tool_calls"] == ["page"])
        print(json.dumps(dict(label=self.args.label, tool_rev=TOOL_REV, control_ok=control_ok, rows=self.rows), indent=1))
        return 0 if control_ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-path", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--chars", type=int, default=110000)
    ap.add_argument("--long-chars", type=int, default=0, help="long mode: characters of the 1x prompt (two streams)")
    ap.add_argument("--streams", type=int, default=0, help="streams mode: generation with 1..N requests at once")
    return Probe(ap.parse_args()).run()


if __name__ == "__main__":
    sys.exit(main())
