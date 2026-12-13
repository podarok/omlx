#!/usr/bin/env python3
"""Quality and speed of the served Gemma build on fixed tasks with known answers (W2 P39, experts per token).

    ec_experts_quality.py --label r8a [--reference r8a] [--port 8000] [--model gemma-4-26B-A4B-it-oQ3e-mtp]

Requests at temperature 0, one at a time, against whatever build oMLX serves now (switch first with
ec_splash_switch.sh, queues paused). Tasks: control (must answer OK), arithmetic, Ukrainian, retrieval from a
~15K-token prompt, a tool call, JSON extraction, a small Python function run in a sandboxed subprocess.
Each task passes or fails on its own check; with --reference the outputs are also compared with that label's
(exact match, shared prefix share). Run the reference twice (r8a, r8b) for the A/A noise.
The control must pass, or the numbers are not results (verdict INVALID, exit 1).
Logs logfmt to stderr and ~/.omlx/logs/ec_experts_quality.log; outputs to ~/.omlx/logs/ec_experts_quality/<label>.json.
Stdlib only.
"""
import argparse
import datetime
import json
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ec_ab_bench import TOOL, find_key, long_text  # noqa: E402

TOOL_REV = "2"
HOME = Path.home() / ".omlx"
LOG = HOME / "logs" / "ec_experts_quality.log"
OUT = HOME / "logs" / "ec_experts_quality"
NEEDLE = "The access code for the archive room is 7319-KX."


def num(text, want, tol=0.006):
    xs = re.findall(r"-?\d+(?:[.,]\d+)?", text.replace(" ", "").replace(" ", ""))
    return any(abs(float(x.replace(",", ".")) - want) <= tol for x in xs)


def json_ok(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except ValueError:
        return False
    return "kyiv solar fund" in str(d.get("name", "")).lower() and str(d.get("year")) == "2019"


def code_ok(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    src = (m.group(1) if m else text) + (
        "\nassert is_palindrome('А роза упала на лапу Азора')\nassert not is_palindrome('energy')\n"
        "assert is_palindrome('No lemon, no melon')\nprint('PASS')\n")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "t.py"
        f.write_text(src)
        try:
            r = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            return False
    return r.stdout.strip().endswith("PASS")


def tool_ok(msg):
    calls = msg.get("tool_calls") or []
    if not calls or calls[0].get("function", {}).get("name") != "page":
        return False
    try:
        return json.loads(calls[0]["function"].get("arguments") or "{}").get("url") == "https://example.org/funding"
    except ValueError:
        return False


def generated(one):
    """Fixed-seed word problems with computed answers: six of each family."""
    rnd, out = random.Random(39), []
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for i in range(6):
        n, v, ah = rnd.choice([4, 8, 15, 16]), rnd.choice([3.2, 3.7, 12.8]), rnd.choice([100, 150, 280, 314])
        out.append((f"gen_battery{i}", one(f"{n} cells of {v} V and {ah} Ah each are in series. Energy in kWh? "
                                           "Give the number with two decimals."), None,
                    lambda t, m, w=round(n * v * ah / 1000, 2): num(t, w, 0.011)))
        p, w, h, e = rnd.randint(6, 24), rnd.choice([410, 450, 550]), rnd.choice([3.5, 4.2, 5.1]), rnd.choice([75, 80, 85])
        out.append((f"gen_solar{i}", one(f"{p} panels of {w} W get {h} peak sun hours a day; the system efficiency is "
                                         f"{e} %. Daily energy in kWh? Give the number with two decimals."), None,
                    lambda t, m, x=round(p * w * h * e / 100 / 1000, 2): num(t, x, 0.011)))
        price, d, tax = rnd.randint(120, 990) * 10, rnd.choice([5, 12, 15, 30]), rnd.choice([7, 20])
        out.append((f"gen_price{i}", one(f"An inverter costs {price} EUR. A {d} % discount applies, then {tax} % VAT "
                                         "is added. Final price in EUR? Give the number with two decimals."), None,
                    lambda t, m, x=round(price * (1 - d / 100) * (1 + tax / 100), 2): num(t, x, 0.011)))
        a, b, c, dd = rnd.randint(12, 99), rnd.randint(12, 99), rnd.randint(100, 999), rnd.randint(10, 99)
        out.append((f"gen_int{i}", one(f"Compute ({a} * {b} + {c}) mod {dd}. Give the number only."), None,
                    lambda t, m, x=(a * b + c) % dd: re.findall(r"-?\d+", t)[-1:] == [str(x)]))
        day = datetime.date(2026, 1, 1) + datetime.timedelta(days=rnd.randint(0, 700))
        out.append((f"gen_weekday{i}", one(f"Which day of the week is {day.isoformat()}? Answer with the English "
                                           "weekday name only."), None,
                    lambda t, m, x=days[day.weekday()]: t.strip().rstrip(".").split()[-1:] == [x]))
    return out


def multi_needle(text):
    codes = ["QF-2281", "LM-7045", "TR-3316", "BX-9902"]
    parts, step = [], len(text) // 5
    for i, c in enumerate(codes):
        parts.append(text[i * step:(i + 1) * step] + f"\n\nArchive box {i + 1} has the label {c}.\n\n")
    hay = "".join(parts) + text[4 * step:]
    return hay, codes


def tasks():
    text = long_text(60000)
    cut = len(text) * 2 // 3
    hay = text[:cut] + "\n\n" + NEEDLE + "\n\n" + text[cut:]
    one = lambda q: [{"role": "user", "content": q}]  # noqa: E731
    hay4, codes = multi_needle(long_text(90000))
    return generated(one) + [
        ("retrieval4", one(hay4 + "\n\nList the labels of archive boxes 1 to 4 in order, comma separated, "
                           "nothing else."), None, lambda t, m: [c for c in codes if c in t] == codes and
         [t.find(c) for c in codes] == sorted(t.find(c) for c in codes)),
    ] + [
        ("control", one("Reply with exactly: OK"), None, lambda t, m: t.strip().rstrip(".") == "OK"),
        ("math_battery", one("A battery bank has 16 cells of 3.2 V and 280 Ah each in series. Its energy in kWh? "
                             "Give the number with two decimals."), None, lambda t, m: num(t, 14.34)),
        ("math_inverter", one("A 5 kW inverter runs for 3.5 hours at 80 % load. How many kWh does it deliver? "
                              "Give the number only."), None, lambda t, m: num(t, 14.0)),
        ("math_mixed", one("Compute 17*23+19 and then the sum of all primes below 30. "
                           "Answer as two numbers separated by a comma."), None,
         lambda t, m: num(t, 410, 0) and num(t, 129, 0)),
        ("uk_capital", one("Яка столиця України? Відповідай одним словом."), None, lambda t, m: "Київ" in t),
        ("uk_february", one("Скільки днів у лютому 2028 року? Відповідай лише числом."), None,
         lambda t, m: num(t, 29, 0) and not num(t, 28, 0)),
        ("retrieval", one(hay + "\n\nWhat is the access code for the archive room? Answer with the code only."),
         None, lambda t, m: "7319-KX" in t),
        ("tool_call", one("Read the page https://example.org/funding and tell me what it says."), [TOOL],
         lambda t, m: tool_ok(m)),
        ("json", one("Return only a JSON object with keys name and year for this sentence: "
                     "'The Kyiv Solar Fund was founded in 2019.'"), None, lambda t, m: json_ok(t)),
        ("code", one("Write a Python function is_palindrome(s) that ignores case, spaces and punctuation and "
                     "works for Cyrillic. Reply with one python code block only."), None, lambda t, m: code_ok(t)),
    ]


def log(**kv):
    line = f"ts={time.strftime('%Y-%m-%dT%H:%M:%S')} " + " ".join(
        f"{k}={json.dumps(v, ensure_ascii=False) if isinstance(v, str) and (' ' in v or not v) else v}"
        for k, v in kv.items())
    print(line, file=sys.stderr, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def chat(args, key, messages, tools, max_tokens):
    body = {"model": args.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
    if tools:
        body["tools"] = tools
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    return msg, d.get("usage", {}), time.time() - t0


def shared(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n / max(len(a), len(b), 1)


def selftest():
    """The checks on known answers, no server."""
    assert num("Energy: 14.34 kWh", 14.34) and num("14,34", 14.34) and not num("14.5", 14.34)
    assert json_ok('{"name": "Kyiv Solar Fund", "year": 2019}') and not json_ok('{"name": "X", "year": 2019}')
    good = "```python\nimport re\ndef is_palindrome(s):\n    t = re.sub(r'[\\W_]', '', s.lower())\n    return t == t[::-1]\n```"
    assert code_ok(good) and not code_ok("```python\ndef is_palindrome(s):\n    return True\n```")
    call = {"tool_calls": [{"function": {"name": "page", "arguments": '{"url": "https://example.org/funding"}'}}]}
    assert tool_ok(call) and not tool_ok({"tool_calls": []})
    assert shared("abcd", "abxy") == 0.5
    one = lambda q: [{"role": "user", "content": q}]  # noqa: E731
    g = {name: (msgs[0]["content"], check) for name, msgs, _, check in generated(one)}
    assert len(g) == 30 and generated(one)[0][1] == list(generated(one))[0][1]  # fixed seed
    q, check = g["gen_int0"]
    a, b, c, d = map(int, re.findall(r"\d+", q)[:4])
    assert check(f"The answer is {(a * b + c) % d}", {}) and not check(f"{(a * b + c) % d + 1}", {})
    q, check = g["gen_weekday0"]
    day = datetime.date.fromisoformat(re.search(r"\d{4}-\d\d-\d\d", q).group(0))
    assert check(day.strftime("%A"), {}) and not check("Funday", {})
    assert datetime.date(2026, 12, 13).strftime("%A") == "Sunday"
    log(event="result", tool_rev=TOOL_REV, label="selftest", verdict="ok")
    return 0


def main():
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--reference")
    p.add_argument("--port", default="8000")
    p.add_argument("--model", default="gemma-4-26B-A4B-it-oQ3e-mtp")
    p.add_argument("--max-tokens", type=int, default=1024)
    args = p.parse_args()
    key = find_key(json.loads((HOME / "settings.json").read_text()))
    ref = json.loads((OUT / f"{args.reference}.json").read_text()) if args.reference else None
    log(event="phase_start", tool_rev=TOOL_REV, label=args.label, reference=args.reference or "none")
    rows, passed, toks, secs = {}, 0, 0, 0.0
    ts = tasks()
    for i, (name, messages, tools, check) in enumerate(ts):
        msg, usage, s = chat(args, key, messages, tools, args.max_tokens)
        text = msg.get("content") or ""
        ok = bool(check(text, msg))
        out = usage.get("completion_tokens", 0)
        rows[name] = {"ok": ok, "text": text, "tool_calls": msg.get("tool_calls"), "out_tokens": out,
                      "seconds": round(s, 2)}
        passed += ok
        if name != "retrieval":
            toks, secs = toks + out, secs + s
        extra = {}
        if ref and name in ref:
            extra = {"same": text == ref[name]["text"], "shared": round(shared(text, ref[name]["text"]), 3)}
        log(event="progress", label=args.label, task=name, done=i + 1, total=len(ts), ok=ok, out_tokens=out,
            seconds=round(s, 1), **extra)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.label}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    res = {"passed": passed, "tasks": len(ts), "tok_s_short": round(toks / secs, 1) if secs else None}
    if ref:
        common = [k for k in rows if k in ref]
        res["same"] = sum(rows[k]["text"] == ref[k]["text"] for k in common)
        res["shared_mean"] = round(sum(shared(rows[k]["text"], ref[k]["text"]) for k in common) / len(common), 3)
    verdict = "ok" if rows["control"]["ok"] else "INVALID(control failed)"
    log(event="result", tool_rev=TOOL_REV, label=args.label, verdict=verdict, **res)
    log(event="phase_end", tool_rev=TOOL_REV, label=args.label)
    print(json.dumps({"label": args.label, "verdict": verdict, **res}))
    return 0 if verdict == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
