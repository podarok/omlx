# SPDX-License-Identifier: Apache-2.0
"""Status of the MTP-head training work that runs beside oMLX, and its ec_dump pass-through.

The training tools (tools/omlx/ec_* in the queue repo) write logfmt lines to
~/.omlx/logs/ec_*.log. This module reads only the tail of each log and the two
queue pause files; it never opens the corpus or the shards.
"""

import asyncio
import json
import re
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

LOG_DIR = Path.home() / ".omlx" / "logs"
PAUSE_LOG = "ec_pause_window.log"
QUEUE_PAUSED = (
    Path("/var/www/energycitizen_worktrees/ec-funders-queue/queue/PAUSED"),
    Path("/var/www/itcare_worktrees/strategy2027-queue/queue/PAUSED"),
)
TAIL_BYTES = 64 * 1024
STALE_S = 120
# Other ec_*.log files are listed only while they changed within this window;
# an unfinished run older than it is abandoned, not stale.
RECENT_S = 24 * 3600
TRAINING_LOGS = {
    "ec_mtp_data.log",
    "ec_mtp_train.log",
    "ec_mtp_dump_check.log",
    "ec_web_corpus.log",
    "ec_tool_paths.log",
    "ec_memit.log",
}
# Trained CORTEX organs (P74): one dir per run, cortex-<run>/organ.json written by
# ec_tool_paths.py organ. Only the json is read, never the weights.
HEADS_DIR = Path.home() / ".omlx" / "ec_mtp_heads"
MAX_ORGANS = 40
MAX_ORGAN_JSON = 512 * 1024
DETAIL_EVENTS = {"eval", "cost", "summary"}
MAX_DETAILS = 16

_PAIR = re.compile(r'([A-Za-z_][\w.-]*)=("(?:[^"\\]|\\.)*"|\S*)')

router = APIRouter(prefix="/admin/api/ec-training", tags=["ec-training"])


def parse_logfmt(line: str) -> dict[str, str]:
    """Split one logfmt line into its fields; quoted values lose their quotes."""
    fields = {}
    for key, value in _PAIR.findall(line):
        if value.startswith('"') and value.endswith('"') and len(value) >= 2:
            value = value[1:-1].replace('\\"', '"')
        fields[key] = value
    return fields


def tail_lines(path: Path, max_bytes: int = TAIL_BYTES) -> list[str]:
    """The whole lines inside the last max_bytes of a file."""
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        start = max(0, size - max_bytes)
        f.seek(start)
        data = f.read().decode("utf-8", errors="replace")
    lines = data.splitlines()
    if start and lines:
        lines = lines[1:]
    return [line for line in lines if line.strip()]


def _age_s(fields: dict[str, str], now: datetime) -> float | None:
    try:
        return round((now - datetime.fromisoformat(fields["ts"])).total_seconds(), 1)
    except (KeyError, ValueError):
        return None


def _progress(fields: dict[str, str], finished: bool, now: datetime) -> dict:
    age = _age_s(fields, now)
    try:
        running = not finished and int(fields["done"]) < int(fields["total"])
    except (KeyError, ValueError):
        running = False
    return {
        "fields": fields,
        "age_s": age,
        "running": running,
        "stale": running and age is not None and STALE_S < age <= RECENT_S,
    }


def summarize_tool(name: str, lines: list[str], now: datetime) -> dict | None:
    """Last progress line, last result line and that run's eval/cost/summary lines."""
    records = [parse_logfmt(line) for line in lines]
    progress = None
    progress_at = -1
    result_at = None
    for i, fields in enumerate(records):
        if fields.get("event") == "progress":
            progress = fields
            progress_at = i
        elif fields.get("event") == "result":
            result_at = i
    if progress is None and result_at is None:
        return None
    details = []
    result = None
    if result_at is not None:
        result = records[result_at]
        for fields in reversed(records[:result_at]):
            if fields.get("event") == "result":
                break
            if fields.get("event") in DETAIL_EVENTS:
                details.append(fields)
        details = details[:MAX_DETAILS][::-1]
    last_ts = next((r["ts"] for r in reversed(records) if "ts" in r), None)
    return {
        "tool": name.removesuffix(".log"),
        "last_ts": last_ts,
        "progress": _progress(
            progress, result_at is not None and result_at > progress_at, now
        )
        if progress
        else None,
        "result": {"fields": result, "age_s": _age_s(result, now)} if result else None,
        "details": details,
    }


def pause_window(lines: list[str], now: datetime) -> dict:
    """A window is active when its last phase_start has no later result line."""
    active = False
    phase = None
    started = None
    reason = None
    last_result = None
    for fields in map(parse_logfmt, lines):
        event = fields.get("event")
        if event == "phase_start":
            if not active:
                started = fields.get("ts")
                reason = fields.get("reason")
            active = True
            phase = fields.get("phase")
        elif event == "result":
            active = False
            last_result = fields
    return {
        "active": active,
        "phase": phase if active else None,
        "reason": reason if active else None,
        "started": started if active else None,
        "last_result": last_result,
    }


def organ_summary(meta: dict) -> dict:
    """One organ run: arm, per-split accuracy base vs organ, held-out change rate, verdict."""
    args = meta.get("args") or {}
    splits = {}
    nonfork = changed = nonfork_fire = fired = 0.0
    for s in (meta.get("summary") or {}).get("split") or []:
        name = s.get("split")
        splits[name] = {
            k: s.get(k)
            for k in ("forks", "top1_base", "top1_organ", "pair_base", "pair_organ", "change_rate", "fire_rate")
        }
        if name != "train" and s.get("nonfork"):
            nonfork += s["nonfork"]
            changed += (s.get("change_rate") or 0) * s["nonfork"]
            if s.get("fire_rate") is not None:
                nonfork_fire += s["nonfork"]
                fired += s["fire_rate"] * s["nonfork"]
    return {
        "run": args.get("run_id"),
        "sham": bool(args.get("sham")),
        "rank": args.get("rank"),
        "gate": args.get("gate", "relu"),
        "standardize": bool(args.get("standardize")),
        "tools": args.get("tools") or "all",
        "seed": args.get("seed"),
        "mix": args.get("mix") or None,
        "params": (meta.get("train") or {}).get("n_params"),
        "train_forks": (meta.get("train") or {}).get("forks"),
        "verdict": meta.get("verdict"),
        "change_heldout": round(changed / nonfork, 5) if nonfork else None,
        "max_change": args.get("max_change"),
        "fire_heldout": round(fired / nonfork_fire, 5) if nonfork_fire else None,
        "max_fire": args.get("max_fire"),
        "splits": splits,
        "tool_rev": meta.get("tool_rev"),
    }


def organs(heads_dir: Path) -> list[dict]:
    """The newest trained organs (organ.json only, bounded), newest first."""
    if not heads_dir.is_dir():
        return []
    found = []
    for path in heads_dir.glob("cortex-*/organ.json"):
        try:
            st = path.stat()
            if st.st_size > MAX_ORGAN_JSON:
                continue
            found.append((st.st_mtime, path))
        except OSError:
            continue
    out = []
    for mtime, path in sorted(found, reverse=True)[:MAX_ORGANS]:
        try:
            meta = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        row = organ_summary(meta)
        row["run"] = row["run"] or path.parent.name.removeprefix("cortex-")
        row["saved"] = datetime.fromtimestamp(mtime).isoformat(timespec="seconds")
        out.append(row)
    return out


def _queue_state(path: Path) -> dict:
    if not path.is_file():
        return {"queue": path.parent.parent.name, "paused": False, "note": None}
    with open(path, "rb") as f:
        note = f.read(300).decode("utf-8", errors="replace").strip()
    return {"queue": path.parent.parent.name, "paused": True, "note": note or None}


def collect(
    log_dir: Path,
    queue_paused: tuple[Path, ...],
    loaded: list[str],
    now: datetime,
    heads_dir: Path | None = None,
) -> dict:
    """The whole panel state, from bounded reads only."""
    tools = []
    pause = {
        "active": False,
        "phase": None,
        "reason": None,
        "started": None,
        "last_result": None,
    }
    for path in sorted(log_dir.glob("ec_*.log")):
        if (
            path.name not in TRAINING_LOGS | {PAUSE_LOG}
            and now.timestamp() - path.stat().st_mtime > RECENT_S
        ):
            continue
        lines = tail_lines(path)
        if path.name == PAUSE_LOG:
            pause = pause_window(lines, now)
            continue
        summary = summarize_tool(path.name, lines, now)
        if summary:
            tools.append(summary)
    tools.sort(key=lambda t: t["last_ts"] or "", reverse=True)
    current = max(
        (t for t in tools if t["progress"]),
        key=lambda t: t["progress"]["fields"].get("ts", ""),
        default=None,
    )
    if loaded:
        model = "loaded"
    elif pause["active"]:
        model = "training"
    else:
        model = "unloaded"
    return {
        "now": now.isoformat(timespec="seconds"),
        "pause_window": pause,
        "current": current["tool"] if current else None,
        "tools": tools,
        "served": {"state": model, "loaded": loaded},
        "queues": [_queue_state(p) for p in queue_paused],
        "organs": organs(heads_dir) if heads_dir else [],
        "stale_after_s": STALE_S,
    }


def _loaded_model_ids() -> list[str]:
    from ..server import _server_state

    if _server_state.engine_pool is None:
        return []
    return _server_state.engine_pool.get_loaded_model_ids()


# Engine counters never reset; the dashboard's Clear stores a baseline that later reads subtract. A new engine
# (another since_unix_ms) starts from zero, so an old baseline no longer applies.
_ORGAN_TOTALS = {"positions_seen": "request_positions", "positions_fired": "request_positions_fired",
                 "requests": "requests", "requests_with_fire": "requests_with_fire"}
_ORGAN_BASE: dict = {}
# Per organ Splash counts positions since load (warmup included) and requests with a fire of that organ; with several
# organs stacked these tell which one fires (the totals only say that one did).
_ORGAN_EACH = ("positions_fired", "requests_with_fire")


def _organ_key(x: dict) -> str:
    return f"{x.get('run')}:{x.get('mode')}"


def _engine_statuses() -> list[dict]:
    from ..server import _server_state

    pool = _server_state.engine_pool
    out = []
    for mid in pool.get_loaded_model_ids() if pool is not None else []:
        status = getattr(getattr(pool.get_entry(mid), "engine", None), "_status", None)
        if isinstance(status, dict):
            out.append(status)
    return out


# Splash's --mtp-adapter: the "draft_adapter" key of its /status. It corrects the drafts alone, so it changes speed and
# not answers, acts behind every token of its list, and has no fire gate.
_DRAFTER_BASE: dict = {}


def _draft_adapter(statuses: list[dict]) -> dict | None:
    found = (s.get("draft_adapter") for s in statuses)
    return next((a for a in found if isinstance(a, dict) and a.get("rank")), None)


def live_drafter(statuses: list[dict]) -> dict | None:
    """The draft module of the serving engine: the target's verdicts on its drafts and on the others, since Clear."""
    a = _draft_adapter(statuses)
    if a is None:
        return None
    base = _DRAFTER_BASE if _DRAFTER_BASE.get("since_unix_ms") == a.get("since_unix_ms") else {}

    def since_clear(now: dict, then: dict) -> dict:
        # An engine that does not count the blocks of a draft reports none.
        n = {k: max(0, now[k] - then.get(k, 0)) if k in now else None for k in ("judged", "accepted", "blocks")}
        return {**n, "rate": n["accepted"] / n["judged"] if n["judged"] else None,
                "in_a_row": n["accepted"] / n["blocks"] if n["blocks"] else None}

    out = {"file": a.get("file"), "rank": a["rank"], "tokens": a.get("tokens")}
    for kind in ("corrected", "plain"):
        out[kind] = since_clear(a[kind], base.get(kind, {}))
    modules, before = a.get("modules") or [], base.get("modules") or []
    out["modules"] = [{"name": m.get("name") or None, "tokens": m.get("tokens"), **since_clear(m, b)}
                      for m, b in zip(modules, before or [{}] * len(modules))]
    return out


# What the time to the first token went to, from the "metrics" of Splash's /status: running totals since its start.
_FIRST_TOKEN_BASE: dict = {}


def _first_token_totals(statuses: list[dict]) -> dict | None:
    for status in statuses:
        m = status.get("metrics") or {}
        parts = m.get("ttft_parts_ms") or {}
        if parts.get("own_prefill") and parts.get("claim_wait"):
            return {"requests": parts["own_prefill"]["samples"], "tokens": m.get("prefill_input_tokens", 0),
                    "read_ms": m.get("prefill_wall_ms", 0.0), "memory_ms": parts["claim_wait"]["total"],
                    "all_ms": sum(p.get("total", 0.0) for p in parts.values())}
    return None


def live_first_token(statuses: list[dict]) -> dict | None:
    """The speed of reading prompts alone, and the wait for memory a request, since Clear.

    The server's own avg_prefill_tps divides by the whole time to the first token, waits included.
    """
    now = _first_token_totals(statuses)
    if now is None:
        return None
    # Fewer requests than at Clear: the engine started again since.
    base = _FIRST_TOKEN_BASE if _FIRST_TOKEN_BASE.get("requests", 0) <= now["requests"] else {}
    n = {k: v - base.get(k, 0) for k, v in now.items()}
    return {"requests": n["requests"],
            "read_tps": 1000 * n["tokens"] / n["read_ms"] if n["read_ms"] > 0 else None,
            "memory_wait_seconds": n["memory_ms"] / n["requests"] / 1000 if n["requests"] else None,
            "memory_wait_share": n["memory_ms"] / n["all_ms"] if n["all_ms"] > 0 else None}


# What a decode cycle spends on routed experts that are not in memory, from the "streamed_experts" of Splash's /status.
_EXPERTS_BASE: dict = {}


def _expert_totals(statuses: list[dict]) -> dict | None:
    for status in statuses:
        decode = (status.get("streamed_experts") or {}).get("decode")
        if decode and decode.get("host_steps"):
            m = status.get("metrics") or {}
            widths = (status.get("scheduler") or {}).get("decode_batches_by_width") or {}
            return {"cycles": sum(widths.values()), "joint_cycles": sum(v for k, v in widths.items() if k != "b1"),
                    "load_ms": decode["host_steps"]["work_ms"]["total"], "cycle_ms": m.get("decode_cycle_ms", 0.0),
                    "routed": decode["routed"], "read": decode["read"], "prefetched": decode["prefetched"],
                    "read_ahead": decode["read_ahead"], "read_bytes": decode["read_bytes"]}
    return None


def live_experts(statuses: list[dict]) -> dict | None:
    """The totals of decode cycles since Clear, and the load of experts a cycle.

    The load runs from the end of the routing to the last expert read. The GPU may run the experts in memory beside it,
    so it is the most that a cycle can wait for the SSD.
    """
    now = _expert_totals(statuses)
    if now is None:
        return None
    base = _EXPERTS_BASE if _EXPERTS_BASE.get("cycles", 0) <= now["cycles"] else {}
    n = {k: v - base.get(k, 0) for k, v in now.items()}
    return {**n, "load_ms_a_cycle": n["load_ms"] / n["cycles"] if n["cycles"] else None,
            "load_share": n["load_ms"] / n["cycle_ms"] if n["cycle_ms"] > 0 else None,
            "hit_rate": 1 - n["read"] / n["routed"] if n["routed"] else None}


def clear_organ_stats(statuses: list[dict] | None = None) -> None:
    """Zero the dashboard's organ and draft module counters from now on (the dashboard's Clear)."""
    if statuses is None:
        statuses = _engine_statuses()
    _DRAFTER_BASE.clear()
    _DRAFTER_BASE.update(_draft_adapter(statuses) or {})
    _FIRST_TOKEN_BASE.clear()
    _FIRST_TOKEN_BASE.update(_first_token_totals(statuses) or {})
    _EXPERTS_BASE.clear()
    _EXPERTS_BASE.update(_expert_totals(statuses) or {})
    _ORGAN_BASE.clear()
    for status in statuses:
        o = status.get("organs")
        if isinstance(o, dict) and o.get("loaded"):
            _ORGAN_BASE.update({k: o.get(src, 0) for k, src in _ORGAN_TOTALS.items()},
                               since=o.get("since_unix_ms"), at_ms=int(datetime.now().timestamp() * 1000),
                               seen=o.get("positions_seen", 0),
                               each={_organ_key(x): {k: x.get(k, 0) for k in _ORGAN_EACH} for x in o["loaded"]})
            return


def live_organs(statuses: list[dict] | None = None) -> dict:
    """Organs the serving engine runs now and how often they fired.

    Splash with the organ hook (branch ec/gemma4-organ, P74) adds an "organs"
    key to its /status, which the Splash engine here polls into ``_status``.
    Shares count ended real requests only (warmup excluded).
    """
    if statuses is None:
        statuses = _engine_statuses()
    for status in statuses:
        o = status.get("organs")
        if isinstance(o, dict) and o.get("loaded"):
            raw = {k: o.get(src, 0) for k, src in _ORGAN_TOTALS.items()}
            base = _ORGAN_BASE if _ORGAN_BASE.get("since") == o.get("since_unix_ms") else {}
            cleared = base.get("at_ms", 0)
            seen = max(0, o.get("positions_seen", 0) - base.get("seen", 0))
            each = base.get("each", {})
            rows = []
            for x in o["loaded"]:
                b = each.get(_organ_key(x), {})
                fired = max(0, x.get("positions_fired", 0) - b.get("positions_fired", 0))
                rows.append({"run": x.get("run"), "mode": x.get("mode"), "input": x.get("input"),
                             "positions_seen": seen, "positions_fired": fired,
                             "fire_rate": fired / seen if seen else None,
                             "requests_with_fire": max(0, x.get("requests_with_fire", 0) - b.get("requests_with_fire", 0))})
            return {
                "organs": rows,
                **{k: max(0, raw[k] - base.get(k, 0)) for k in raw},
                "recent": [r for r in (o.get("recent") or [])
                           if not cleared or r.get("ended_unix_ms", 0) > cleared][-8:],
            }
    return {"organs": [], "positions_seen": 0, "positions_fired": 0,
            "note": "engine reports no organs"}


@router.get("/organs-live")
async def organs_live() -> dict:
    """Live organ and draft module stats for the dashboard's speed block."""

    def read() -> dict:
        statuses = _engine_statuses()
        return {**live_organs(statuses), "drafter": live_drafter(statuses), "first_token": live_first_token(statuses),
                "experts": live_experts(statuses)}

    return await asyncio.to_thread(read)


# One ec_dump request may prefill a long prompt behind the loops' requests.
DUMP_TIMEOUT_S = 900


def _splash_engine():
    """The loaded Splash engine (it has a client to Splash's own API), or None."""
    from ..server import _server_state

    pool = _server_state.engine_pool
    for mid in pool.get_loaded_model_ids() if pool is not None else []:
        engine = getattr(pool.get_entry(mid), "engine", None)
        if callable(getattr(engine, "benchmark_endpoint", None)) and getattr(engine, "_client", None) is not None:
            return engine
    return None


def dump_body(body: object, model: str) -> dict | None:
    """The Splash completions body of an ec_dump pass-through, or None for a body this route refuses.

    Only an exact token prompt and the ec_dump object pass; the rest is fixed: one greedy token, background
    priority. Splash checks ec_dump itself (absolute path in an existing directory, positions)."""
    if not isinstance(body, dict):
        return None
    prompt, dump = body.get("prompt"), body.get("ec_dump")
    if not (isinstance(prompt, list) and prompt and all(type(t) is int and t >= 0 for t in prompt)):
        return None
    if not (isinstance(dump, dict) and isinstance(dump.get("path"), str)):
        return None
    return {"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0, "priority": "background",
            "ec_dump": dump}


@router.post("/dump")
async def dump(request: Request) -> JSONResponse:
    """ec_dump pass-through to the served Splash (P74 step 6): the training data client
    (ec_mtp_data.py dump-live) writes hidden states of the live model without a second copy.

    409 while oMLX has requests in flight on the engine (the client waits and retries) or no
    Splash engine is loaded; the request counts as active meanwhile, so the model is not
    evicted as idle."""
    engine = _splash_engine()
    if engine is None:
        return JSONResponse({"state": "no_engine"}, status_code=409)
    try:
        body = dump_body(await request.json(), engine._repo_id)
    except ValueError:
        body = None
    if body is None:
        return JSONResponse({"state": "refused", "error": 'body must be {"prompt": [token ids], "ec_dump": {...}}'},
                            status_code=400)
    if engine.has_active_requests():
        return JSONResponse({"state": "busy", "active": engine.active_request_count()}, status_code=409)
    with engine.outside_requests():
        reply = await engine._client.post("/v1/completions", json=body, timeout=DUMP_TIMEOUT_S)
    try:
        payload = reply.json()
    except ValueError:
        payload = {"text": reply.text[:500]}
    return JSONResponse({"state": "done" if reply.is_success else "error", "status": reply.status_code,
                         "reply": payload}, status_code=200 if reply.is_success else 502)


@router.get("")
async def training_status() -> dict:
    """Pause window, training tools' progress and results, served model, queue pauses."""
    return await asyncio.to_thread(
        collect, LOG_DIR, QUEUE_PAUSED, _loaded_model_ids(), datetime.now(), HEADS_DIR
    )
