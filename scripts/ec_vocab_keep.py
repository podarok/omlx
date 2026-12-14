#!/usr/bin/env python3
"""Write Splash keep-lists for Gemma 4 from what our own queue loops generate.

Two lists, both `# splash-keep-list v1 vocab=N` then ascending token ids:
  drafter  tokens the loops generated (reasoning, text, tool arguments) plus an always-keep set.
           Lossless in use: the full target verifies every draft.
  output   every token except far scripts and tokens holding a Russian-only letter (ы э ъ ё).

The lists are built on four sessions of five and scored on the fifth: the share of
held-out generated tokens each list covers. Reads the opencode store read-only; no
model is loaded, only the tokenizer, from disk. Logs logfmt to
~/.omlx/logs/ec_vocab_keep.log; conversation text is never written anywhere.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import collections
import json
import pathlib
import sqlite3
import time
import unicodedata

TOOL_REV = "2"
HOME = pathlib.Path.home()
MODEL = HOME / ".omlx/models/Jundot/gemma-4-26B-A4B-it-oQ3e-mtp"
DB = HOME / ".local/share/opencode/opencode.db"
# Working directories of the loops whose sessions are counted: EC_LOOP_DIRS=/abs/dir1:/abs/dir2
DIRS = tuple(d for d in os.environ.get("EC_LOOP_DIRS", "").split(":") if d)
if not DIRS:
    raise SystemExit("set EC_LOOP_DIRS to the loops' working directories, colon-separated")
LOG = HOME / ".omlx/logs/ec_vocab_keep.log"
OUT = HOME / ".omlx/splash-keep"
NEAR = {"LATIN", "CYRILLIC", "GREEK"}
RUSSIAN_ONLY = set("ыэъёЫЭЪЁ")


def log(**kv):
    line = "ts=%s " % time.strftime("%Y-%m-%dT%H:%M:%S") + " ".join("%s=%s" % (k, v) for k, v in kv.items())
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def classify(piece, special):
    """special | neutral (no letters) | near | russian (a Russian-only letter) | far."""
    if special:
        return "special"
    scripts = set()
    for ch in piece:
        if unicodedata.category(ch).startswith("L"):
            scripts.add((unicodedata.name(ch, "") or "OTHER").split()[0])
    if not scripts:
        return "neutral"
    if not scripts <= NEAR:
        return "far"
    return "russian" if RUSSIAN_ONLY & set(piece) else "near"


def generated_texts(directories):
    """(session id, text) for every part a model generated in the queue loops."""
    con = sqlite3.connect("file:%s?mode=ro" % DB, uri=True)
    marks = ",".join("?" * len(directories))
    sids = [r[0] for r in con.execute(
        "select id from session_v2 where directory in (%s) order by time_created" % marks, directories)]
    for sid in sids:
        for ptype, pdata in con.execute("select type, data from session_part where session_id=?", (sid,)):
            if ptype not in ("reasoning", "text", "tool"):
                continue
            p = json.loads(pdata)
            text = p.get("text") if ptype != "tool" else json.dumps((p.get("state") or {}).get("input") or {}, ensure_ascii=False)
            if text:
                yield sid, text
    con.close()


def controls(tok, kinds):
    """Known answers for the classifier, checked on the real vocabulary."""
    want = [("hello", "near"), ("Привіт", "near"), ("выход", "russian"), ("это", "russian"),
            ("漢字", "far"), ("한국", "far"), ("123", "neutral"), ("{\"", "neutral")]
    ok = all(classify(p, False) == k for p, k in want)
    ids = tok.encode("Привіт, це перевірка", add_special_tokens=False)
    ok = ok and all(kinds[i] in ("near", "neutral") for i in ids)
    ids = tok.encode("выход из системы это объём", add_special_tokens=False)
    ok = ok and any(kinds[i] == "russian" for i in ids)
    return ok


def write_list(path, ids, vocab):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# splash-keep-list v1 vocab=%d\n" % vocab + "".join("%d\n" % i for i in sorted(ids)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-count", type=int, default=1, help="a generated token is kept from this many occurrences")
    ap.add_argument("--short", type=int, default=3, help="near-script tokens up to this many characters are always kept")
    ap.add_argument("--holdout-every", type=int, default=5)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--corpus", type=pathlib.Path, nargs="+", default=[],
                    help="text files (e.g. Ukrainian articles) whose tokens the drafter list keeps too; every "
                         "--holdout-every-th file is held out to score the list with and without them")
    ap.add_argument("--corpus-from", type=pathlib.Path, help="a file naming --corpus files, one path a line")
    args = ap.parse_args()
    if args.corpus_from:
        args.corpus += [pathlib.Path(p) for p in args.corpus_from.read_text().splitlines() if p.strip()]
    t0 = time.time()
    log(event="phase_start", phase="vocab", tool_rev=TOOL_REV)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    vocab = len(tok)
    special = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
    pieces = tok.convert_ids_to_tokens(list(range(vocab)))
    kinds = [classify((p or "").replace("▁", ""), i in special) for i, p in enumerate(pieces)]
    if not controls(tok, kinds):
        log(event="result", tool_rev=TOOL_REV, verdict="INVALID(control failed)")
        raise SystemExit(1)
    by_kind = collections.Counter(kinds)
    log(event="phase_end", phase="vocab", vocab=vocab, **{"n_%s" % k: v for k, v in sorted(by_kind.items())})

    log(event="phase_start", phase="count", tool_rev=TOOL_REV)
    train, held = collections.Counter(), collections.Counter()
    order, parts, last = {}, 0, time.time()
    for sid, text in generated_texts(DIRS):
        bucket = held if order.setdefault(sid, len(order)) % args.holdout_every == args.holdout_every - 1 else train
        bucket.update(tok.encode(text, add_special_tokens=False))
        parts += 1
        if time.time() - last >= 10:
            last = time.time()
            log(event="progress", phase="count", sessions=len(order), parts=parts, elapsed_s=round(last - t0))
    log(event="phase_end", phase="count", sessions=len(order), parts=parts,
        train_tokens=sum(train.values()), held_tokens=sum(held.values()),
        train_distinct=len(train), held_distinct=len(held))
    if not held or not train:
        log(event="result", tool_rev=TOOL_REV, verdict="INVALID(no data)")
        raise SystemExit(1)

    always = {i for i, k in enumerate(kinds)
              if k in ("special", "neutral") or (k == "near" and len((pieces[i] or "").replace("▁", "")) <= args.short)}
    drafter = always | {i for i, c in train.items() if c >= args.min_count}
    output = {i for i, k in enumerate(kinds) if k in ("special", "neutral", "near")}
    full = always | {i for i, c in (train + held).items() if c >= args.min_count}
    if args.corpus:
        ctrain, cheld = collections.Counter(), collections.Counter()
        for n, path in enumerate(args.corpus):
            (cheld if n % args.holdout_every == args.holdout_every - 1 else ctrain).update(
                tok.encode(path.read_text(errors="replace"), add_special_tokens=False))
        if not cheld:
            log(event="result", tool_rev=TOOL_REV, verdict="INVALID(no held-out corpus file)")
            raise SystemExit(1)
        ctotal = sum(cheld.values())
        ccover = lambda keep: sum(c for i, c in cheld.items() if i in keep) / ctotal
        with_corpus = drafter | {i for i, c in ctrain.items() if c >= args.min_count}
        log(event="coverage", list="drafter", corpus_files=len(args.corpus), corpus_held_tokens=ctotal,
            corpus_held_cover_without=round(ccover(drafter), 5), corpus_held_cover_with=round(ccover(with_corpus), 5),
            loops_held_cover_with=round(sum(c for i, c in held.items() if i in with_corpus) / sum(held.values()), 5),
            kept_with=len(with_corpus))
        full |= {i for i, c in (ctrain + cheld).items() if c >= args.min_count}

    total = sum(held.values())
    cover = lambda keep: sum(c for i, c in held.items() if i in keep) / total
    held_kinds = collections.Counter()
    for i, c in held.items():
        held_kinds[kinds[i]] += c
    log(event="coverage", list="drafter", kept=len(drafter), always=len(always), held_cover=round(cover(drafter), 5))
    log(event="coverage", list="output", kept=len(output), held_cover=round(cover(output), 6),
        held_russian=held_kinds["russian"], held_far=held_kinds["far"], held_tokens=total)
    # The control with a known answer: every held-out token is in the full vocabulary.
    if cover(set(range(vocab))) != 1.0:
        log(event="result", tool_rev=TOOL_REV, verdict="INVALID(control failed)")
        raise SystemExit(1)

    write_list(args.out / "gemma4-drafter-keep.txt", full, vocab)
    write_list(args.out / "gemma4-output-keep.txt", output, vocab)
    log(event="result", tool_rev=TOOL_REV, verdict="ok", drafter_written=len(full), output_written=len(output),
        drafter_file=args.out / "gemma4-drafter-keep.txt", output_file=args.out / "gemma4-output-keep.txt",
        elapsed_s=round(time.time() - t0))


if __name__ == "__main__":
    main()
