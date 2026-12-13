#!/usr/bin/env python3
"""Count Gemma 4 tokens of queue folders, as if all their text files were one prompt.

Usage: ec_queue_tokens.py TOKENIZER_JSON DIR [DIR...]
Reads every UTF-8 file under each DIR (binary files are counted and skipped) and
tokenizes it with the model's own tokenizer.json, offline, no weights.
Control first: an empty string gives 0 tokens, a Ukrainian/markdown sample decodes
back to itself, and ten copies cost no more than ten times one; a failed control
means no result.
Logs logfmt to stderr and ~/.omlx/logs/ec_queue_tokens.log.
"""
import collections
import json
import os
import sys
import time
from pathlib import Path

from tokenizers import Tokenizer

TOOL_REV = "1"
LOG = Path.home() / ".omlx/logs/ec_queue_tokens.log"


def log(**kv):
    line = f"ts={time.strftime('%Y-%m-%dT%H:%M:%S')} " + " ".join(
        f"{k}={json.dumps(v, ensure_ascii=False) if isinstance(v, str) and (' ' in v or not v) else v}"
        for k, v in kv.items())
    print(line, file=sys.stderr, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def count(tok, text):
    return len(tok.encode(text, add_special_tokens=False).ids)


def control(tok):
    ok = count(tok, "") == 0 and count(tok, "hello") >= 1
    sample = "Привіт, світе!\n| col | 42 |\n```py\nx = 1\n```\n"
    ok = ok and tok.decode(tok.encode(sample, add_special_tokens=False).ids) == sample
    ok = ok and count(tok, sample * 10) <= 10 * count(tok, sample) + 10
    log(event="result", tool_rev=TOOL_REV, label="control", verdict="ok" if ok else "FAIL")
    return ok


def main():
    tok = Tokenizer.from_file(sys.argv[1])
    log(event="phase_start", tool_rev=TOOL_REV, dirs=len(sys.argv) - 2)
    if not control(tok):
        sys.exit("control failed: no result")
    total_t = total_b = 0
    for root in sys.argv[2:]:
        per, skipped, nbytes, files, last = collections.Counter(), 0, 0, 0, time.time()
        for d, _, fs in os.walk(root):
            if "/.git" in d:
                continue
            for f in fs:
                raw = Path(d, f).read_bytes()
                try:
                    s = raw.decode("utf-8")
                except UnicodeDecodeError:
                    skipped += 1
                    continue
                per[os.path.splitext(f)[1] or "(none)"] += count(tok, s)
                nbytes += len(raw)
                files += 1
                if time.time() - last > 10:
                    log(event="progress", dir=root, files=files, tokens=sum(per.values()))
                    last = time.time()
        t = sum(per.values())
        total_t += t
        total_b += nbytes
        top = ",".join(f"{e}:{n}" for e, n in per.most_common(4))
        log(event="result", tool_rev=TOOL_REV, dir=root, files=files, binary_skipped=skipped,
            bytes=nbytes, tokens=t, bytes_per_token=round(nbytes / max(t, 1), 2), top=top)
    log(event="result", tool_rev=TOOL_REV, label="total", bytes=total_b, tokens=total_t)
    log(event="phase_end", tool_rev=TOOL_REV)


if __name__ == "__main__":
    main()
