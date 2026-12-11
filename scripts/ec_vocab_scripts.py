#!/usr/bin/env python3
"""Count how a HuggingFace tokenizer.json vocabulary splits by Unicode script.

Stdlib only. Writes logfmt lines to stdout and ~/.omlx/logs/ec_vocab_scripts.log.
"""
import argparse
import collections
import json
import re
import time
import unicodedata
from pathlib import Path

TOOL_REV = "1"
LOG = Path("~/.omlx/logs/ec_vocab_scripts.log").expanduser()
SPECIAL_RE = re.compile(r"^<.*>$")
NEEDED_SCRIPTS = {"LATIN", "CYRILLIC", "GREEK"}
OTHER = "other"
MIN_LISTED = 50

# (token, expected class): checked before any counting.
CONTROLS = [
    ("hello", "LATIN"),
    ("▁Привіт", "CYRILLIC"),
    ("漢字", "CJK"),
    ("한국", "HANGUL"),
    ("123", "neutral"),
    ("▁::", "neutral"),
    ("aб", "mixed"),
]


def emit(line):
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def char_script(ch):
    """Script of a letter (first word of its Unicode name); None for non-letters."""
    if not unicodedata.category(ch).startswith("L"):
        return None
    name = unicodedata.name(ch, "")
    return name.split()[0] if name else OTHER


def token_info(tok, added):
    """Return (class, set of letter scripts) for one token."""
    if tok in added or SPECIAL_RE.match(tok):
        return "special", set()
    scripts = {s for s in map(char_script, tok) if s is not None}
    if not scripts:
        return "neutral", scripts
    if OTHER in scripts:
        return OTHER, scripts
    if len(scripts) == 1:
        return scripts.pop(), scripts
    return "mixed", scripts


def controls_ok():
    return all(token_info(t, set())[0] == want for t, want in CONTROLS)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", required=True, type=Path)
    args = ap.parse_args()
    t0 = time.time()
    emit(f"phase_start tool={Path(__file__).name} tool_rev={TOOL_REV} tokenizer={args.tokenizer.name}")

    if not controls_ok():
        emit("control_ok=False")
        raise SystemExit(1)

    data = json.loads(args.tokenizer.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    tokens = list(vocab) if isinstance(vocab, dict) else [entry[0] for entry in vocab]
    added = {t["content"] for t in data.get("added_tokens", [])}

    counts = collections.Counter()
    needed = 0
    for tok in tokens:
        cls, scripts = token_info(tok, added)
        counts[cls] += 1
        if cls in ("special", "neutral") or cls in NEEDED_SCRIPTS:
            needed += 1
        elif cls == "mixed" and scripts <= NEEDED_SCRIPTS:
            needed += 1

    total = len(tokens)

    def share(n):
        return f"{100 * n / total:.2f}"

    for cls, n in counts.most_common():
        if n >= MIN_LISTED:
            emit(f"class name={cls} tokens={n} share={share(n)}")
    rest = sum(n for n in counts.values() if n < MIN_LISTED)
    if rest:
        emit(f"class name=rest tokens={rest} share={share(rest)}")

    droppable = total - needed
    emit(
        f"result tool_rev={TOOL_REV} control_ok=True vocab={total} "
        f"needed={needed} needed_share={share(needed)} "
        f"droppable={droppable} droppable_share={share(droppable)} "
        f"elapsed_s={time.time() - t0:.1f}"
    )


if __name__ == "__main__":
    main()
