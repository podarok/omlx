# SPDX-License-Identifier: Apache-2.0
"""Read-only status of the MTP-head training work that runs beside oMLX.

The training tools (tools/omlx/ec_* in the queue repo) write logfmt lines to
~/.omlx/logs/ec_*.log. This module reads only the tail of each log and the two
queue pause files; it never opens the corpus or the shards.
"""

import asyncio
import re
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter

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
}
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


def _queue_state(path: Path) -> dict:
    if not path.is_file():
        return {"queue": path.parent.parent.name, "paused": False, "note": None}
    with open(path, "rb") as f:
        note = f.read(300).decode("utf-8", errors="replace").strip()
    return {"queue": path.parent.parent.name, "paused": True, "note": note or None}


def collect(
    log_dir: Path, queue_paused: tuple[Path, ...], loaded: list[str], now: datetime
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
        "stale_after_s": STALE_S,
    }


def _loaded_model_ids() -> list[str]:
    from ..server import _server_state

    if _server_state.engine_pool is None:
        return []
    return _server_state.engine_pool.get_loaded_model_ids()


@router.get("")
async def training_status() -> dict:
    """Pause window, training tools' progress and results, served model, queue pauses."""
    return await asyncio.to_thread(
        collect, LOG_DIR, QUEUE_PAUSED, _loaded_model_ids(), datetime.now()
    )
