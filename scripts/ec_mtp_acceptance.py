#!/usr/bin/env python3
"""Does Gemma 4's MTP drafter pay on our agent workload? Acceptance gate for the Splash drafter.

For continuation points cut from real opencode conversations (inside a reasoning, tool-call or
answer part), the target generates up to --max-new tokens greedily, one row at a time. Before every
target step the checkpoint's own drafter (BF16, as shipped, mlx-vlm code) drafts a depth-4 chain from
the same state an MTP round would start from; the chain is compared with the target's own tokens.
That gives accepted tokens per round at depth 1..4 per text kind, and a cost model with Splash step
costs turns them into a predicted speedup and a GO / NO-GO.

Controls (a failed control means the numbers are not results):
  copy  - a public text (the repo LICENSE) asked back verbatim: the target must reproduce it and the
          drafter's first token must be accepted >= --copy-min-accept of the time.
  blind - on the first real point the drafter is also run with its hidden-state input zeroed; its
          depth-1 acceptance must fall below --blind-max-ratio of the normal one (proves the hidden
          state is wired the way the drafter needs it).

Privacy: conversation text stays in memory; the results file and log hold counts, kinds and hashes.
Logs logfmt to ~/.omlx/logs/ec_mtp_acceptance.log; per-point results (resumable) next to it.
Run with the oMLX bundle's Python and its site-packages on PYTHONPATH (see --help epilog).
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import hashlib
import json
import math
import pathlib
import random
import sqlite3
import statistics
import time

TOOL_REV = "3"


def free_pct():
    import subprocess
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    return int(out.split("free percentage:")[1].split("%")[0])


class LowMemory(RuntimeError):
    pass
HOME = pathlib.Path.home()
LOG = HOME / ".omlx/logs/ec_mtp_acceptance.log"
RESULTS_DIR = HOME / ".omlx/logs/ec_mtp_acceptance"
MODEL = HOME / ".omlx/models/Jundot/gemma-4-26B-A4B-it-oQ3e-mtp"
DB = HOME / ".local/share/opencode/opencode.db"
# Working directories of the loops whose sessions are sampled: EC_LOOP_DIRS=/abs/dir1:/abs/dir2
DIRS = tuple(d for d in os.environ.get("EC_LOOP_DIRS", "").split(":") if d)
if not DIRS:
    raise SystemExit("set EC_LOOP_DIRS to the loops' working directories, colon-separated")
KINDS = ("reasoning", "tool", "prose")
DEPTHS = (1, 2, 3, 4)
EPILOG = """real run (one process, target + drafter, about 17 GB peak):
  B=/Applications/oMLX.app/Contents/Resources/Python
  PYTHONPATH=$B/framework-mlx-base/lib/python3.11/site-packages nice -n 10 \\
    $B/cpython-3.11/bin/python3 /var/www/omlx/scripts/ec_mtp_acceptance.py --run-id r1
rerun with the same --run-id resumes; --dry-run touches no weights."""


def log(**kv):
    line = "ts=%s %s" % (time.strftime("%Y-%m-%dT%H:%M:%S"), " ".join("%s=%s" % (k, v) for k, v in kv.items()))
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


class Progress:
    def __init__(self, phase, total):
        self.phase, self.total, self.t0, self.last = phase, total, time.time(), 0.0

    def tick(self, done, **kv):
        now = time.time()
        if now - self.last >= 10 or done == self.total:
            self.last = now
            el = now - self.t0
            eta = el / done * (self.total - done) if done else 0
            log(event="progress", phase=self.phase, done=done, total=self.total, elapsed_s=round(el), eta_s=round(eta), **kv)


# ---------------------------------------------------------------- conversations

def window_ms(date, spec):
    out = []
    for w in spec.split(","):
        a, b = w.split("-")
        f = lambda hm: int(time.mktime(time.strptime("%s %s" % (date, hm), "%Y-%m-%d %H:%M")) * 1000)
        out.append((f(a), f(b)))
    return out


def load_sessions(args):
    """Rebuild OpenAI-style message lists for the clean Gemma sessions (read-only)."""
    wins = window_ms(args.date, args.windows)
    con = sqlite3.connect("file:%s?mode=ro" % DB, uri=True)
    sessions = {}
    for sid, d in con.execute(
            "select id, directory from session_v2 where model like ? and directory in (%s) order by time_created" % ",".join("?" * len(DIRS)),
            ("%gemma-4-26B-A4B%",) + DIRS):
        rows = con.execute("select id, type, time_created, data from session_message where session_id=? order by seq", (sid,)).fetchall()
        rows = [r for r in rows if r[1] in ("user", "assistant")]
        if not rows:
            continue
        t0, t1 = rows[0][2], rows[-1][2]
        if not any(a <= t0 and t1 <= b for a, b in wins):
            continue
        parts = {}
        for mid, ordn, ptype, pdata in con.execute(
                "select message_id, ordinal, type, data from session_part where session_id=? order by message_id, ordinal", (sid,)):
            parts.setdefault(mid, []).append((ordn, ptype, json.loads(pdata)))
        msgs, points = [], []
        for mid, mtype, _, data in rows:
            data = json.loads(data)
            if mtype == "user":
                msgs.append({"role": "user", "content": data.get("text") or ""})
                continue
            m = {"role": "assistant", "content": ""}
            tool_msgs, plist = [], []
            for ordn, ptype, p in sorted(parts.get(mid, []), key=lambda x: x[0]):
                if ptype == "reasoning" and p.get("text"):
                    m["reasoning_content"] = (m.get("reasoning_content", "") + p["text"])
                    plist.append(("reasoning", ordn, p["text"], None))
                elif ptype == "text" and p.get("text"):
                    m["content"] += p["text"]
                    plist.append(("prose", ordn, p["text"], None))
                elif ptype == "tool":
                    st = p.get("state") or {}
                    args_ = st.get("input") or {}
                    m.setdefault("tool_calls", []).append(
                        {"id": p["id"], "type": "function", "function": {"name": p["name"], "arguments": args_}})
                    out = "".join(c.get("text", "") for c in (st.get("content") or []) if isinstance(c, dict))
                    tool_msgs.append({"role": "tool", "tool_call_id": p["id"], "content": out or str(st.get("status"))})
                    plist.append(("tool", ordn, json.dumps(args_, ensure_ascii=False), p["name"]))
            msgs.append(m)
            for kind, ordn, text, name in plist:
                points.append({"sid": sid, "mid": mid, "ordn": ordn, "kind": kind, "text": text, "name": name, "upto": len(msgs)})
            msgs.extend(tool_msgs)
        sessions[sid] = {"msgs": msgs, "points": points}
    con.close()
    return sessions


def render(tok, tpl, msgs, **kw):
    return tok.apply_chat_template(msgs, chat_template=tpl, tokenize=False, enable_thinking=True, **kw)


def cut_prompt(tok, tpl, sess, pt, rng):
    """Prompt = rendered history through the point's assistant message, cut inside that part."""
    full = render(tok, tpl, sess["msgs"][: pt["upto"]], add_generation_prompt=False)
    if pt["kind"] == "tool":
        start = full.rfind("call:%s{" % pt["name"])
        if start < 0:
            return None
        start += len("call:%s{" % pt["name"])
        end = full.find("<tool_call|>", start)
    else:
        start = full.rfind(pt["text"][:60])
        end = start + len(pt["text"])
    if start < 0 or end - start < 40:
        return None
    pos = start + int((end - start) * rng.uniform(0.15, 0.75))
    if pt["kind"] != "tool":
        nxt = full.find(" ", pos, end)
        pos = nxt if nxt > 0 else pos
    return full[:pos]


def workload_mix(tok, sessions):
    n = {k: 0 for k in KINDS}
    for s in sessions.values():
        for pt in s["points"]:
            n[pt["kind"]] += len(tok(pt["text"], add_special_tokens=False)["input_ids"])
    tot = sum(n.values()) or 1
    return n, {k: n[k] / tot for k in KINDS}


def select_points(args, tok, tpl, sessions):
    rng = random.Random(args.seed)
    by_kind = {k: [] for k in KINDS}
    for s in sessions.values():
        for pt in s["points"]:
            if len(pt["text"]) >= 80:
                by_kind[pt["kind"]].append(pt)
    chosen = []
    prog = Progress("select", args.per_kind * len(KINDS))
    for kind in KINDS:
        cands = by_kind[kind][:]
        rng.shuffle(cands)
        per_sess, got = {}, 0
        cap = args.per_session if len(cands) >= 4 * args.per_kind else args.per_kind  # scarce kind: take what exists
        for pt in cands:
            if got >= args.per_kind:
                break
            if per_sess.get(pt["sid"], 0) >= cap:
                continue
            prompt = cut_prompt(tok, tpl, sessions[pt["sid"]], pt, rng)
            if prompt is None:
                continue
            ids = tok(prompt, add_special_tokens=False)["input_ids"]
            if not (args.min_ctx <= len(ids) <= args.max_ctx):
                continue
            pid = hashlib.sha1(("%s/%s/%s" % (pt["mid"], pt["ordn"], args.seed)).encode()).hexdigest()[:12]
            chosen.append({"id": pid, "kind": kind, "ids": ids, "sid": pt["sid"][-6:]})
            per_sess[pt["sid"]] = per_sess.get(pt["sid"], 0) + 1
            got += 1
            prog.tick(len(chosen), kind=kind)
    return chosen, {k: len(v) for k, v in by_kind.items()}


def copy_control_prompt(tok, tpl):
    src = pathlib.Path("/var/www/omlx/LICENSE").read_text()[:1600]
    head, rest = src[:120], src[120:]
    msgs = [{"role": "user", "content": "Copy the following text exactly, character for character, with no commentary:\n\n" + src}]
    prompt = tok.apply_chat_template(msgs, chat_template=tpl, tokenize=False, add_generation_prompt=True, enable_thinking=False) + head
    return tok(prompt, add_special_tokens=False)["input_ids"], rest


# ---------------------------------------------------------------- model run

class Runner:
    def __init__(self, args, tok):
        import mlx.core as mx
        import mlx_vlm.models.gemma4 as g4
        from mlx_vlm import load
        from mlx_vlm.speculative.drafters.gemma4_assistant import Gemma4AssistantDraftModel, ModelConfig

        for cls in (g4.Model,):  # the drafter tensors are loaded below, not into the target
            orig = cls.sanitize
            cls.sanitize = (lambda o: lambda self, w: {k: v for k, v in o(self, w).items() if ".mtp." not in k})(orig)
        self.mx, self.tok, self.args = mx, tok, args
        self.rng = random.Random(args.seed)
        # rev 1 had no ceiling: prefill pushed the machine 9 GB into swap.
        mx.set_memory_limit(int(args.mem_limit_gb * 2**30))
        mx.set_cache_limit(2 * 2**30)
        self.model, _ = load(str(MODEL))
        self.lm = self.model.language_model
        cfg = json.loads((MODEL / "config.json").read_text())["text_config"]["mtp_assistant_config"]
        self.drafter = Gemma4AssistantDraftModel(ModelConfig.from_dict(cfg))
        w = mx.load(str(MODEL / "model-mtp.safetensors"))
        w = {k[len("language_model.mtp."):]: v for k, v in w.items()}
        self.drafter.load_weights(list(self.drafter.sanitize(w).items()), strict=True)
        mx.eval(self.drafter.parameters())
        self.drafter.bind(self.model)
        self.stop = {1, 106, 50} | {tok.convert_tokens_to_ids(t) for t in ("<turn|>", "<|tool_response>")}

    def _greedy(self, x):
        return self.mx.argmax(x[:, -1:, :], axis=-1).astype(self.mx.int32)

    def _draft(self, cache, kv_len, tok_id, hidden, depth=4):
        d = self.drafter
        d.set_shared_kv(self.lm.shared_kv_from_cache(cache), kv_len, position=max(kv_len - 1, 0), kv_valid_len=kv_len)
        out = d.draft_block(tok_id, hidden, None, depth + 1, self._greedy, self.mx.int32, greedy=True)
        d.release_shared_kv()
        return out

    def pick(self, logits, sample):
        """Greedy, or the queues' sampler: top-k, then top-p, at a temperature.

        The drafter drafts greedily, so a sampled target token equals the
        draft with exactly the probability a lossless verifier accepts it.
        """
        mx, a = self.mx, self.args
        row = logits.reshape(-1)
        if not sample:
            return int(mx.argmax(row).item())
        idx = mx.argpartition(-row, a.top_k)[: a.top_k]
        vals = (row[idx].astype(mx.float32) / a.temperature).tolist()
        pairs = sorted(zip(vals, idx.tolist()), reverse=True)
        top = pairs[0][0]
        ws = [math.exp(v - top) for v, _ in pairs]
        total, cum, keep = sum(ws), 0.0, 0
        for w in ws:
            keep += 1
            cum += w / total
            if cum >= a.top_p:
                break
        return self.rng.choices([t for _, t in pairs[:keep]], weights=ws[:keep])[0]

    def run_point(self, ids, max_new, blind=False, sample=False):
        mx, lm = self.mx, self.lm
        cache = lm.make_cache()
        h = None
        t0 = last = time.time()
        for i in range(0, len(ids), self.args.prefill_chunk):
            h = lm.model(mx.array([ids[i: i + self.args.prefill_chunk]]), cache=cache, skip_final_norm=True)[:, -1:, :]
            # Every layer's KV, not only what h needs, or the graph of the
            # unevaluated ones grows with each chunk.
            mx.eval(h, [c.state for c in cache])
            mx.clear_cache()
            if time.time() - last >= 10:
                last = time.time()
                free = free_pct()
                log(event="progress", phase="prefill", done=i + self.args.prefill_chunk, total=len(ids),
                    elapsed_s=round(last - t0), free_pct=free, active_gb=round(mx.get_active_memory() / 2**30, 1),
                    peak_gb=round(mx.get_peak_memory() / 2**30, 1))
                if free < self.args.stop_free_pct:
                    raise LowMemory("free %d%% during prefill at %d of %d" % (free, i, len(ids)))
        kv = len(ids)
        hn = lm.speculative_draft_hidden(h)
        g = self.pick(lm.logits_from_hidden(hn), sample)
        gen, drafts, blinds = [], [], []
        t0 = last = time.time()
        for step in range(max_new):
            dr = self._draft(cache, kv, g, hn)
            if blind:
                blinds.append(self._draft(cache, kv, g, mx.zeros_like(hn)))
                mx.eval(blinds[-1])
            # A draft left lazy keeps this step's copy of the target KV alive.
            mx.eval(dr)
            if time.time() - last >= 1:
                last = time.time()
                free, active = free_pct(), mx.get_active_memory() / 2**30
                if step % 10 == 0 or free < self.args.stop_free_pct + 15:
                    log(event="progress", phase="decode", done=step, total=max_new, elapsed_s=round(last - t0),
                        ctx=kv, free_pct=free, active_gb=round(active, 1), peak_gb=round(mx.get_peak_memory() / 2**30, 1))
                if free < self.args.stop_free_pct or active > self.args.mem_limit_gb - 2:
                    raise LowMemory("free %d%% active %.1f GB in decode at step %d ctx %d" % (free, active, step, kv))
            drafts.append(dr)
            gen.append(g)
            if g in self.stop:
                break
            h = lm.model(mx.array([[g]]), cache=cache, skip_final_norm=True)
            kv += 1
            hn = lm.speculative_draft_hidden(h)
            g = self.pick(lm.logits_from_hidden(hn), sample)
        drafts = [[int(x) for x in d.reshape(-1).tolist()] for d in drafts]
        blinds = [[int(x) for x in d.reshape(-1).tolist()] for d in blinds]
        timing = self.time_passes(cache, kv, g, hn)
        del cache
        mx.clear_cache()
        return gen, drafts, blinds, timing

    def time_passes(self, cache, kv, g, hn):
        """Drafter chain and target verify of 1+D rows at this context, as mlx-vlm runs them."""
        mx, lm, out = self.mx, self.lm, {}
        for depth in DEPTHS:
            ts = []
            for _ in range(4):
                t = time.perf_counter()
                mx.eval(self._draft(cache, kv, g, hn, depth))
                ts.append(time.perf_counter() - t)
            out["draft_ms_d%d" % depth] = round(statistics.median(ts[1:]) * 1000, 2)
        for rows in (1, 2, 3, 4, 5):
            ts = []
            for _ in range(3):  # the cache is thrown away after this, so appending rows is harmless
                t = time.perf_counter()
                mx.eval(lm.model(mx.array([[g] * rows]), cache=cache, skip_final_norm=True))
                ts.append(time.perf_counter() - t)
            out["verify_ms_r%d" % rows] = round(statistics.median(ts) * 1000, 2)
        return out


def kinds_of(tok, start_kind, gen):
    state, out = start_kind, []
    for t in gen:
        s = tok.convert_ids_to_tokens(t)
        if s == "<|channel>":
            state = "reasoning"
        elif s == "<channel|>":
            state = "prose"
        elif s == "<|tool_call>":
            state = "tool"
        elif s == "<tool_call|>":
            state = "prose"
        out.append(state)
    return out


def accept_lens(gen, drafts, depth):
    """a_t = leading matches of the depth-chain drafted at step t against the target's own next tokens."""
    out = []
    for t in range(len(gen)):
        if t + depth >= len(gen):
            break
        ref = gen[t + 1: t + 1 + depth]
        a = 0
        while a < depth and drafts[t][a] == ref[a]:
            a += 1
        out.append(a)
    return out


# ---------------------------------------------------------------- cost model

def verify_ms(rows, args):
    return args.step1 + (args.step8 - args.step1) * (rows - 1) / 7.0


def analyse(args, recs, mix):
    """Per kind x depth: mean accepted, k-th token conditional acceptance, predicted speedup (bf16, q4)."""
    table = {}
    for kind in KINDS + ("mix",):
        for depth in DEPTHS:
            for prec, pass_ms in (("bf16", args.pass_bf16), ("q4", args.pass_q4)):
                tok_sum = time_sum = n = acc_sum = 0
                if kind == "mix":
                    continue
                for r in recs:
                    for a, ctx, k in zip(r["acc"][str(depth)], r["ctx"], r["kinds"]):
                        if k != kind:
                            continue
                        cost = verify_ms(1 + depth, args) + depth * (pass_ms + args.kv_ms_per_262k * ctx / 262144.0)
                        tok_sum += 1 + a
                        time_sum += cost
                        acc_sum += a
                        n += 1
                if n:
                    table[(kind, depth, prec)] = {"n": n, "acc": acc_sum / n, "speedup": tok_sum / time_sum * args.step1}
    for depth in DEPTHS:
        for prec in ("bf16", "q4"):
            inv = sum(mix[k] / table[(k, depth, prec)]["speedup"] for k in KINDS if (k, depth, prec) in table)
            w = sum(mix[k] for k in KINDS if (k, depth, prec) in table)
            if inv:
                table[("mix", depth, prec)] = {"n": 0, "acc": float("nan"), "speedup": w / inv}
    cond = {}
    for kind in KINDS:
        for k in DEPTHS:
            num = den = 0
            for r in recs:
                for a, kk in zip(r["acc"]["4"], r["kinds"]):
                    if kk == kind and a >= k - 1:
                        den += 1
                        num += a >= k
            cond[(kind, k)] = (num / den if den else float("nan"), den)
    return table, cond


def bootstrap(args, recs, mix, depth, prec, iters=400, seed=1):
    rng = random.Random(seed)
    vals = []
    for _ in range(iters):
        sample = [rng.choice(recs) for _ in recs]
        t, _ = analyse(args, sample, mix)
        if ("mix", depth, prec) in t:
            vals.append(t[("mix", depth, prec)]["speedup"])
    vals.sort()
    return vals[int(0.05 * len(vals))], vals[int(0.95 * len(vals)) - 1]


def self_check(args, tok):
    """Known answers for the arithmetic (no weights): matcher, kind tracker, cost model."""
    gen = [10, 11, 12, 13, 14, 15]
    drafts = [[11, 12, 99, 0], [12, 13, 14, 15], [0, 0, 0, 0], [14, 15, 0, 0], [15, 0, 0, 0], [0, 0, 0, 0]]
    ok = accept_lens(gen, drafts, 1) == [1, 1, 0, 1, 1] and accept_lens(gen, drafts, 4) == [2, 4]
    ch = [tok.convert_tokens_to_ids(t) for t in ("<channel|>", "<|tool_call>")]
    ok = ok and kinds_of(tok, "reasoning", [5, ch[0], 5, ch[1], 5]) == ["reasoning", "prose", "prose", "tool", "tool"]
    perfect = {"id": "x", "n_gen": 100, "timing": {}, "kinds": ["prose"] * 100, "ctx": [0] * 100,
               "acc": {str(d): [d] * 100 for d in DEPTHS}}
    t, cond = analyse(args, [perfect], {"reasoning": 0.0, "tool": 0.0, "prose": 1.0})
    want = 5 * args.step1 / (verify_ms(5, args) + 4 * args.pass_q4)
    ok = ok and abs(t[("prose", 4, "q4")]["speedup"] - want) < 1e-9 and abs(t[("mix", 4, "q4")]["speedup"] - want) < 1e-9
    ok = ok and cond[("prose", 4)][0] == 1.0
    log(event="control", control="self_check", ok=ok, perfect_d4_q4_speedup=round(want, 3))
    return ok


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="sampling, counts and token lengths only: no weights loaded")
    p.add_argument("--run-id", default="r1")
    p.add_argument("--date", default="2026-12-11")
    p.add_argument("--windows", default="13:12-13:46,15:53-23:59", help="local HH:MM-HH:MM; a session must lie wholly inside one")
    p.add_argument("--per-kind", type=int, default=17)
    p.add_argument("--per-session", type=int, default=3)
    p.add_argument("--min-ctx", type=int, default=6000)
    p.add_argument("--max-ctx", type=int, default=30000)
    p.add_argument("--max-new", type=int, default=200)
    p.add_argument("--prefill-chunk", type=int, default=1024)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy; the queues run 1.0 (the controls stay greedy)")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--step1", type=float, default=24.5, help="Splash ms per 1-row step")
    p.add_argument("--step8", type=float, default=31.7, help="Splash ms per 8-row step")
    p.add_argument("--pass-bf16", type=float, default=5.5)
    p.add_argument("--pass-q4", type=float, default=1.5)
    p.add_argument("--kv-ms-per-262k", type=float, default=3.6)
    p.add_argument("--go", type=float, default=1.15)
    p.add_argument("--copy-min-accept", type=float, default=0.8)
    p.add_argument("--blind-max-ratio", type=float, default=0.8)
    p.add_argument("--min-free-pct", type=int, default=40)
    p.add_argument("--stop-free-pct", type=int, default=25, help="stop mid-run when free memory falls below this")
    p.add_argument("--mem-limit-gb", type=float, default=20.0, help="MLX memory limit")
    p.add_argument("--first", type=int, default=0, help="run only the N shortest points (a memory trial)")
    args = p.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    tpl = (MODEL / "chat_template.jinja").read_text()
    log(event="phase_start", phase="select", tool_rev=TOOL_REV, run_id=args.run_id, dry_run=args.dry_run)
    sessions = load_sessions(args)
    ntok, mix = workload_mix(tok, sessions)
    points, cands = select_points(args, tok, tpl, sessions)
    copy_ids, copy_rest = copy_control_prompt(tok, tpl)
    ctxs = [len(pt["ids"]) for pt in points]
    log(event="phase_end", phase="select", sessions=len(sessions), cand_reasoning=cands["reasoning"], cand_tool=cands["tool"],
        cand_prose=cands["prose"], **{"points_%s" % k: sum(pt["kind"] == k for pt in points) for k in KINDS},
        **{"work_tok_%s" % k: ntok[k] for k in KINDS}, **{"mix_%s" % k: round(mix[k], 3) for k in KINDS},
        ctx_min=min(ctxs, default=0), ctx_med=int(statistics.median(ctxs)) if ctxs else 0, ctx_max=max(ctxs, default=0),
        prefill_tok_total=sum(ctxs) + len(copy_ids), copy_prompt_tok=len(copy_ids))
    if args.dry_run:
        ok = self_check(args, tok)
        log(event="result", tool_rev=TOOL_REV, run_id=args.run_id, dry_run=True, points=len(points), self_check_ok=ok, verdict="dry-run")
        return

    if args.first:
        points = sorted(points, key=lambda pt: len(pt["ids"]))
        points = points[: args.first] if args.first > 0 else points[args.first:]  # negative: the longest
    free = free_pct()
    if free < args.min_free_pct:
        log(event="result", tool_rev=TOOL_REV, run_id=args.run_id, verdict="aborted", reason="memory_free_%d_pct" % free)
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res_path = RESULTS_DIR / ("%s.jsonl" % args.run_id)
    done = {}
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            r = json.loads(line)
            done[r["id"]] = r
    runner = None
    try:
        log(event="phase_start", phase="load", tool_rev=TOOL_REV)
        t = time.time()
        runner = Runner(args, tok)
        log(event="phase_end", phase="load", s=round(time.time() - t, 1))

        log(event="phase_start", phase="controls", tool_rev=TOOL_REV)
        gen, drafts, _, timing = runner.run_point(copy_ids, 160)
        text = tok.decode(gen)
        # The model may drop the indent the cut left at the head of the rest.
        squash = lambda s: " ".join(s.split())
        copy_ok_text = squash(copy_rest).startswith(squash(text)[:200]) and len(text.strip()) >= 200
        a1 = accept_lens(gen, drafts, 1)
        copy_acc = sum(a1) / max(len(a1), 1)
        a4 = accept_lens(gen, drafts, 4)
        log(event="phase_end", phase="controls", control="copy", text_match=copy_ok_text, accept_d1=round(copy_acc, 3),
            mean_acc_d4=round(sum(a4) / max(len(a4), 1), 2), copy_gen_len=len(text.strip()),
            copy_gen_head=json.dumps(text[:90]), copy_want_head=json.dumps(copy_rest[:90]), **timing)
        controls_ok = copy_ok_text and copy_acc >= args.copy_min_accept and self_check(args, tok)

        log(event="phase_start", phase="measure", tool_rev=TOOL_REV, points=len(points), resumed=len(done))
        prog = Progress("measure", len(points))
        for i, pt in enumerate(points):
            if pt["id"] in done:
                continue
            blind = i == 0
            t = time.time()
            free = free_pct()
            if free < args.stop_free_pct:
                log(event="result", tool_rev=TOOL_REV, run_id=args.run_id, verdict="aborted",
                    reason="memory_free_%d_pct" % free, points_done=len(done))
                return
            try:
                gen, drafts, blinds, timing = runner.run_point(pt["ids"], args.max_new, blind=blind, sample=args.temperature > 0)
            except LowMemory as e:
                log(event="result", tool_rev=TOOL_REV, run_id=args.run_id, verdict="aborted",
                    reason=str(e).replace(" ", "_"), points_done=len(done))
                return
            kinds = kinds_of(tok, pt["kind"], gen)
            # a round started at step t drafts gen[t+1..]; it counts for the kind of the first drafted token
            rec = {"id": pt["id"], "kind": pt["kind"], "ctx0": len(pt["ids"]), "n_gen": len(gen), "timing": timing,
                   "acc": {str(d): accept_lens(gen, drafts, d) for d in DEPTHS}}
            rec["kinds"] = [kinds[min(t + 1, len(kinds) - 1)] for t in range(len(gen))]
            rec["ctx"] = [len(pt["ids"]) + t for t in range(len(gen))]
            if blind:
                rec["blind_acc_d1"] = accept_lens(gen, blinds, 1)
            done[pt["id"]] = rec
            with res_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            prog.tick(len([q for q in points if q["id"] in done]), last_kind=pt["kind"], last_gen=len(gen), last_s=round(time.time() - t, 1))
        recs = [done[pt["id"]] for pt in points if pt["id"] in done]
        log(event="phase_end", phase="measure", points=len(recs))
    finally:
        del runner
        import gc

        gc.collect()

    blind_rec = recs[0] if recs and "blind_acc_d1" in recs[0] else None
    if blind_rec:
        normal = sum(blind_rec["acc"]["1"]) / max(len(blind_rec["acc"]["1"]), 1)
        zeroed = sum(blind_rec["blind_acc_d1"]) / max(len(blind_rec["blind_acc_d1"]), 1)
        blind_ok = zeroed < args.blind_max_ratio * normal
        log(event="control", control="blind", accept_d1=round(normal, 3), accept_d1_zero_hidden=round(zeroed, 3), ok=blind_ok)
        controls_ok = controls_ok and blind_ok

    table, cond = analyse(args, recs, mix)
    for (kind, depth, prec), v in sorted(table.items()):
        log(event="table", kind=kind, depth=depth, prec=prec, n=v["n"], mean_accepted=round(v["acc"], 3), speedup=round(v["speedup"], 3))
    for (kind, k), (pr, den) in sorted(cond.items()):
        log(event="cond", kind=kind, k=k, p_accept_given_prev=round(pr, 3), n=den)
    tim = {}
    for r in recs:
        for key, v in r["timing"].items():
            tim.setdefault(key, []).append(v)
    log(event="timing", **{k: statistics.median(v) for k, v in sorted(tim.items())})
    best = max(DEPTHS, key=lambda d: table.get(("mix", d, "q4"), {"speedup": 0})["speedup"])
    sp = table[("mix", best, "q4")]["speedup"]
    lo, hi = bootstrap(args, recs, mix, best, "q4")
    verdict = ("GO" if sp >= args.go else "NO-GO") if controls_ok else "INVALID(control failed)"
    log(event="result", tool_rev=TOOL_REV, run_id=args.run_id, points=len(recs), temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, tokens=sum(r["n_gen"] for r in recs),
        controls_ok=controls_ok, best_depth=best, mix_speedup_q4=round(sp, 3), ci90_lo=round(lo, 3), ci90_hi=round(hi, 3),
        mix_speedup_bf16=round(table[("mix", best, "bf16")]["speedup"], 3), go_threshold=args.go, verdict=verdict)


if __name__ == "__main__":
    main()
