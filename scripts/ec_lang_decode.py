#!/usr/bin/env python3
"""Decode cost of generated text by kind (Ukrainian / English / code-JSON / mixed), P11.

Usage: ec_lang_decode.py --db COPY_OF_opencode.db --tokenizer tokenizer.json \
         --window LABEL START END [--window ...] [--log-dir ~/.omlx/logs/splash]
START/END are local times, e.g. 2026-12-14T07:24 2026-12-14T08:20.

1. Reads the queue loops' assistant messages (opencode session_message/session_part,
   Gemma model) completed in each window and rebuilds what the model generated:
   reasoning text, reply text, tool-call names/keys (code) and tool-call string values.
2. Splits that text into lines, labels each line uk / mixed / en / code, tokenizes the
   whole message once with the model's tokenizer.json and gives each token the label of
   the line it starts in: tokens per word and per character, share of tokens by kind.
3. Joins each message to Splash's "Done" line by (input+cache.read, cache.read,
   output+reasoning) exactly and the nearest time within 60 s, one to one, and to its
   "MTP" line by request number and time. A request takes the kind holding >= 70 % of
   its tokens, else "mixed_req". Per kind: tokens a cycle (output / (drafted + not
   drafted)), accepted a drafted chain, lookup share of cycles, median tok/s.
   Second method for tokens a cycle: median of Splash's printed tok/cycle on requests
   >= 90 % one kind. Third: least squares cycles ~ tokens of each kind, all requests.
Control first (a failed control means no result): fixed sentences tokenize to known
counts, fixed lines get the right label, a known message joins to its known request.
Logs logfmt to stderr and ~/.omlx/logs/ec_lang_decode.log. Read only; pass a DB copy.
"""
import argparse
import bisect
import datetime as dt
import gzip
import json
import re
import sqlite3
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

TOOL_REV = "2"
LOG = Path.home() / ".omlx/logs/ec_lang_decode.log"
KINDS = ("uk", "en", "code", "mixed")
MODEL = "gemma-4-26B-A4B-it-oQ3e-mtp"
CODE_SYMS = set('{}[]()<>=;$\\|`_/"\'#*~^&@+')
DONE_RE = re.compile(r"^(\d\d):(\d\d):(\d\d) Done · request (\d+) · input ([\d,]+) · cached ([\d,]+) · "
                     r"output ([\d,]+) · .*· ([\d.]+) tok/s · ([\d.]+) tok/cycle")
MTP_RE = re.compile(r"^(\d\d):(\d\d):(\d\d) MTP · request (\d+) · drafted (\d+) .*· accepted (\d+) "
                    r".*· not drafted (\d+) \(lookup chain (\d+)")


def log(**kv):
    line = f"ts={time.strftime('%Y-%m-%dT%H:%M:%S')} " + " ".join(
        f"{k}={json.dumps(v, ensure_ascii=False) if isinstance(v, str) and (' ' in v or not v) else v}"
        for k, v in kv.items())
    print(line, file=sys.stderr, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def label(line):
    letters = [c for c in line if c.isalpha()]
    if not letters:
        return None if not line.strip() else "code"
    cyr = sum(1 for c in letters if "Ѐ" <= c <= "ӿ")
    frac = cyr / len(letters)
    if frac >= 0.6:
        return "uk"
    if frac >= 0.15:
        return "mixed"
    s = line.strip()
    # ponytail: symbol-density heuristic; inline `paths` in English prose count as code
    return "code" if sum(c in CODE_SYMS for c in s) / len(s) > 0.06 else "en"


def segments(parts):
    """(text, forced_kind or None) pieces of what the model generated for one message."""
    out = []
    for typ, d in parts:
        if typ in ("reasoning", "text"):
            out.append((d.get("text") or "", None))
        elif typ == "tool":
            out.append((d.get("name", ""), "code"))
            stack = [(d.get("state") or {}).get("input")]
            while stack:
                v = stack.pop()
                if isinstance(v, dict):
                    for k, x in v.items():
                        out.append((k, "code"))
                        stack.append(x)
                elif isinstance(v, list):
                    stack.extend(v)
                elif isinstance(v, str):
                    out.append((v, None))
                elif v is not None:
                    out.append((str(v), "code"))
    return out


def measure(tok, segs):
    """Tokens, words, chars per kind for a list of (text, forced_kind)."""
    acc = {k: [0, 0, 0] for k in KINDS}
    for text, forced in segs:
        if not text:
            continue
        starts, kinds, prev, fence = [], [], "en", False
        pos = 0
        for ln in text.split("\n"):
            if ln.lstrip().startswith("```"):
                fence, k = not fence, "code"
            else:
                k = forced or ("code" if fence else label(ln)) or prev
            prev = k
            starts.append(pos)
            kinds.append(k)
            a = acc[k]
            a[1] += len(re.findall(r"\w+", ln))
            a[2] += sum(1 for c in ln if not c.isspace())
            pos += len(ln) + 1
        for s, _ in tok.encode(text, add_special_tokens=False).offsets:
            acc[kinds[bisect.bisect_right(starts, s) - 1]][0] += 1
    return acc


def read_log(path, day):
    """Done and MTP rows with absolute local timestamps; day rolls over when the clock goes back."""
    done, mtp, prev = [], [], None
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", errors="replace") as f:
        for line in f:
            m = DONE_RE.match(line) or MTP_RE.match(line)
            if not m:
                continue
            sec = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
            if prev is not None and sec < prev - 43200:
                day += dt.timedelta(days=1)
            prev = sec
            ts = dt.datetime.combine(day, dt.time()).timestamp() + sec
            g = [int(x.replace(",", "")) if x.replace(",", "").isdigit() else float(x) for x in m.groups()[3:]]
            if " Done · " in line:
                done.append(dict(t=ts, req=g[0], inp=g[1], cached=g[2], out=g[3], tps=g[4], tpc=g[5]))
            else:
                mtp.append(dict(t=ts, req=g[0], drafted=g[1], acc=g[2], notd=g[3], lookup=g[4]))
    return done, mtp


def load_logs(log_dir):
    files = sorted(log_dir.glob("omlx--gemma-4-26B-A4B-it-oQ3e-mtp-*.log.*.gz"))
    done, mtp, last = [], [], None
    for p in files:
        last = dt.date.fromisoformat(p.name.split(".log.")[1][:10])
        d, m = read_log(p, last)
        done += d
        mtp += m
    for p in log_dir.glob("omlx--gemma-4-26B-A4B-it-oQ3e-mtp-*.log"):
        d, m = read_log(p, last + dt.timedelta(days=1))
        done += d
        mtp += m
    by_req = {}
    for m in mtp:
        by_req.setdefault(m["req"], []).append(m)
    for d in done:
        c = [m for m in by_req.get(d["req"], []) if abs(m["t"] - d["t"]) <= 5]
        d["mtp"] = min(c, key=lambda m: abs(m["t"] - d["t"])) if c else None
    return done


def load_messages(db, t0, t1):
    con = sqlite3.connect(db)
    rows = con.execute(
        "select id, data from session_message where type='assistant' and time_created between ? and ?",
        (int(t0 * 1000) - 3600_000, int(t1 * 1000))).fetchall()
    msgs = []
    for mid, data in rows:
        d = json.loads(data)
        tm, tk = d.get("time", {}), d.get("tokens")
        end = tm.get("streamed") or tm.get("completed")
        if (d.get("model") or {}).get("id") != MODEL or not tk or not end or not t0 <= end / 1000 < t1:
            continue
        parts = [(t, json.loads(p)) for t, p in con.execute(
            "select type, data from session_part where message_id=? order by ordinal", (mid,))]
        cr = tk.get("cache", {}).get("read", 0)
        msgs.append(dict(id=mid, t=end / 1000, inp=tk["input"] + cr, cached=cr,
                         out=tk["output"] + tk.get("reasoning", 0), parts=parts))
    con.close()
    return msgs


def join(msgs, done):
    idx = {}
    for d in done:
        idx.setdefault((d["inp"], d["cached"], d["out"]), []).append(d)
    used, pairs = set(), []
    for m in msgs:
        c = [d for d in idx.get((m["inp"], m["cached"], m["out"]), [])
             if id(d) not in used and abs(d["t"] - m["t"]) <= 60]
        if c:
            d = min(c, key=lambda d: abs(d["t"] - m["t"]))
            used.add(id(d))
            pairs.append((m, d))
    return pairs


def read_keep(path):
    return {int(x) for x in Path(path).read_text().split("\n")[1:] if x.strip()}


def coverage(tok, files, keep):
    """Per kind of line: tokens of `files`, and the share of them (all, distinct) a keep-list holds."""
    ids = {k: [] for k in KINDS}
    for p in files:
        for ln in Path(p).read_text(errors="replace").split("\n"):
            k = label(ln)
            if k:
                ids[k] += tok.encode(ln, add_special_tokens=False).ids
    return {k: (len(v), sum(i in keep for i in v) / len(v) if v else None,
                sum(i in keep for i in set(v)) / len(set(v)) if v else None) for k, v in ids.items()}


def control(tok, done, db):
    fixed = {"Сонячна станція заряджає акумулятор удень, а вночі живить будинок.": 22,
             "The solar station charges the battery by day and powers the house at night.": 15,
             '{"command": "git status --short", "timeout": 120}': 17}
    ok_tok = all(len(tok.encode(s, add_special_tokens=False).ids) == n for s, n in fixed.items())
    lab = {"Сонячна станція заряджає акумулятор удень.": "uk", "The station charges the battery.": "en",
           'x = foo(bar["k"]);': "code", "Оновив tools/README.md і RULES": "mixed", "  ": None}
    ok_lab = all(label(s) == k for s, k in lab.items())
    # known pair, 2026-12-14 08:18:24: request 493 (input 28,870, cached 28,832, output 332)
    t = dt.datetime(2026, 12, 14, 8, 18, 24).timestamp()
    pairs = join(load_messages(db, t - 30, t + 30), done)
    ok_join = any(d["req"] == 493 and m["out"] == 332 and m["cached"] == 28832 for m, d in pairs)
    ok = ok_tok and ok_lab and ok_join
    log(event="result", tool_rev=TOOL_REV, label="control", tokenizer=ok_tok, classifier=ok_lab,
        join=ok_join, verdict="ok" if ok else "FAIL")
    return ok


def window(tok, db, done, name, t0, t1):
    log(event="phase_start", tool_rev=TOOL_REV, window=name)
    msgs = load_messages(db, t0, t1)
    tot = {k: [0, 0, 0] for k in KINDS}
    last, start = time.time(), time.time()
    for i, m in enumerate(msgs, 1):
        acc = measure(tok, segments(m["parts"]))
        m["kt"] = {k: acc[k][0] for k in KINDS}
        for k in KINDS:
            for j in range(3):
                tot[k][j] += acc[k][j]
        if time.time() - last > 10:
            el = time.time() - start
            log(event="progress", window=name, done=i, total=len(msgs), eta_s=round(el / i * (len(msgs) - i)))
            last = time.time()
    wdone = [d for d in done if t0 <= d["t"] < t1]
    pairs = join(msgs, done)
    pairs = [(m, d) for m, d in pairs if d["mtp"]]
    all_t = sum(sum(m["kt"].values()) for m in msgs)
    log(event="result", tool_rev=TOOL_REV, window=name, label="join", messages=len(msgs), done_lines=len(wdone),
        joined_with_mtp=len(pairs), msg_match=round(len(pairs) / max(len(msgs), 1), 3),
        done_match=round(len(pairs) / max(len(wdone), 1), 3),
        rebuilt_vs_reported=round(all_t / max(sum(m["out"] for m in msgs), 1), 3))
    rows = {}
    for m, d in pairs:
        s = sum(m["kt"].values()) or 1
        k, f = max(((k, m["kt"][k] / s) for k in KINDS), key=lambda x: x[1])
        rows.setdefault(k if f >= 0.7 else "mixed_req", []).append((m, d, f))
    # least squares: cycles_r = sum_k c_k * tokens_rk, tokens scaled to Splash output
    X, y = [], []
    for m, d in pairs:
        s = sum(m["kt"].values())
        if s:
            X.append([m["kt"][k] * d["out"] / s for k in KINDS])
            y.append(d["mtp"]["drafted"] + d["mtp"]["notd"])
    c = np.linalg.lstsq(np.array(X, float), np.array(y, float), rcond=None)[0] if X else [0] * 4
    for k in KINDS + ("mixed_req",):
        t, w, ch = tot.get(k, (0, 0, 0))
        r = rows.get(k, [])
        out = sum(d["out"] for _, d, _ in r)
        cyc = sum(d["mtp"]["drafted"] + d["mtp"]["notd"] for _, d, _ in r)
        dr = sum(d["mtp"]["drafted"] for _, d, _ in r)
        clean = [d["tpc"] for _, d, f in r if f >= 0.9]
        ls = c[KINDS.index(k)] if k in KINDS else 0
        log(event="result", tool_rev=TOOL_REV, window=name, kind=k, tokens=t,
            share=round(t / max(all_t, 1), 3), tok_per_word=round(t / w, 2) if w else "-",
            tok_per_char=round(t / ch, 3) if ch else "-", n_req=len(r), out=out,
            tok_per_cycle=round(out / cyc, 2) if cyc else "-",
            acc_per_chain=round(sum(d["mtp"]["acc"] for _, d, _ in r) / dr, 2) if dr else "-",
            lookup_share=round(sum(d["mtp"]["lookup"] for _, d, _ in r) / cyc, 3) if cyc else "-",
            tps_median=round(statistics.median(d["tps"] for _, d, _ in r), 1) if r else "-",
            tpc_clean_median=round(statistics.median(clean), 2) if clean else "-", n_clean=len(clean),
            tpc_lstsq=round(1 / ls, 2) if ls > 0 else "-")
    log(event="phase_end", tool_rev=TOOL_REV, window=name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--log-dir", default=str(Path.home() / ".omlx/logs/splash"))
    ap.add_argument("--window", nargs=3, action="append", default=[], metavar=("LABEL", "START", "END"))
    ap.add_argument("--files", nargs="+", default=[], help="also: tokenizer cost by kind of these text files")
    ap.add_argument("--keep-list", action="append", default=[],
                    help="with --files: share of each kind's tokens this splash keep-list holds (repeatable)")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    log(event="phase_start", tool_rev=TOOL_REV, windows=len(a.window), files=len(a.files), keep_lists=len(a.keep_list))
    if a.keep_list:
        # Control: a list of every id holds all of a file's tokens; a list of one id none of a Ukrainian line's.
        probe = Path(a.files[0]) if a.files else None
        full = coverage(tok, [probe], set(range(tok.get_vocab_size()))) if probe else {}
        one = {k: v for k, v in coverage(tok, [probe], {0}).items() if v[0]} if probe else {}
        if not probe or any(v[1] != 1.0 for v in full.values() if v[0]) or any(v[1] != 0.0 for v in one.values()):
            log(event="result", tool_rev=TOOL_REV, label="keep_control", verdict="FAIL")
            sys.exit("keep-list control failed: no result")
        for path in a.keep_list:
            keep = read_keep(path)
            for k, (n, share, distinct) in coverage(tok, a.files, keep).items():
                log(event="result", tool_rev=TOOL_REV, window="keep", list=Path(path).name, list_ids=len(keep), kind=k,
                    tokens=n, in_list=round(share, 4) if share is not None else "-",
                    distinct_in_list=round(distinct, 4) if distinct is not None else "-")
        if not a.window:
            log(event="phase_end", tool_rev=TOOL_REV)
            return
    done = load_logs(Path(a.log_dir))
    log(event="progress", phase="logs", done_lines=len(done), with_mtp=sum(1 for d in done if d["mtp"]))
    if not control(tok, done, a.db):
        sys.exit("control failed: no result")
    if a.files:
        tot = {k: [0, 0, 0] for k in KINDS}
        for p in a.files:
            for k, v in measure(tok, [(Path(p).read_text(errors="replace"), None)]).items():
                tot[k] = [x + y for x, y in zip(tot[k], v)]
        for k, (t, w, ch) in tot.items():
            log(event="result", tool_rev=TOOL_REV, window="files", kind=k, tokens=t,
                tok_per_word=round(t / w, 2) if w else "-", tok_per_char=round(t / ch, 3) if ch else "-")
    for name, s, e in a.window:
        window(tok, a.db, done, name, dt.datetime.fromisoformat(s).timestamp(), dt.datetime.fromisoformat(e).timestamp())
    log(event="phase_end", tool_rev=TOOL_REV)


if __name__ == "__main__":
    main()
