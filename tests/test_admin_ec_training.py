# SPDX-License-Identifier: Apache-2.0
"""Known-answer tests for the MTP training monitor's log reader and endpoint."""

import os
from datetime import datetime

from fastapi import FastAPI
from fastapi.testclient import TestClient

from omlx.admin import ec_training

NOW = datetime(2026, 12, 16, 23, 15, 0)

PAUSE_ACTIVE = """\
ts=2026-12-16T23:06:10 tool=ec_pause_window tool_rev=1 event=dry_run reason="W2 P48 first training window" queues="/a /b"
ts=2026-12-16T23:06:34 tool=ec_pause_window tool_rev=1 event=phase_start phase=pause reason="W2 P48 first training window" cmds=/x.sh
ts=2026-12-16T23:09:03 tool=ec_pause_window tool_rev=1 event=phase_start phase=run
"""

PAUSE_DONE = (
    PAUSE_ACTIVE
    + """\
ts=2026-12-16T23:40:00 tool=ec_pause_window tool_rev=1 event=phase_end phase=run
ts=2026-12-16T23:40:01 tool=ec_pause_window tool_rev=1 event=phase_start phase=restore run_rc=0
ts=2026-12-16T23:41:00 tool=ec_pause_window tool_rev=1 event=result phase=restore verdict=ok run_rc=0 smoke=ok unpaused=1
"""
)

TRAIN = """\
ts=2026-12-16T22:50:00 event=result tool_rev=1 cmd=selftest verdict=FAIL
ts=2026-12-16T22:55:31 event=progress phase=eval_trained done=8 total=8 elapsed_s=0
ts=2026-12-16T22:55:31 event=eval head=trained lang=uk starts=192 tpc=2.2188 p1=0.7292 p2=0.4571 p3=0.3594 p4=0.3043
ts=2026-12-16T22:55:31 event=cost lang=uk tpc_stock=2.2188 gain=-0.0209 s_step=0.0136
ts=2026-12-16T22:55:31 event=cleanup temp_left=False
ts=2026-12-16T22:55:31 event=result tool_rev=1 cmd=selftest verdict=OK smoke=ok
"""

DATA = """\
ts=2026-12-16T23:13:39 event=progress phase=dump-mlx done=16 total=48 elapsed_s=266 eta_s=533
ts=2026-12-16T23:14:57 event=progress phase=dump-mlx done=23 total=48 elapsed_s=345 eta_s=375
"""


def _lines(text):
    return text.splitlines()


def test_parse_logfmt_quoted_and_json_values():
    line = (
        'ts=2026-12-16T23:13:43 event=result reason="two words \\"q\\"" '
        'hidden={"cos_min":0.49,"cos_med":0.97} verdict=fail empty='
    )
    assert ec_training.parse_logfmt(line) == {
        "ts": "2026-12-16T23:13:43",
        "event": "result",
        "reason": 'two words "q"',
        "hidden": '{"cos_min":0.49,"cos_med":0.97}',
        "verdict": "fail",
        "empty": "",
    }


def test_pause_window_active_until_result():
    active = ec_training.pause_window(_lines(PAUSE_ACTIVE), NOW)
    assert active == {
        "active": True,
        "phase": "run",
        "reason": "W2 P48 first training window",
        "started": "2026-12-16T23:06:34",
        "last_result": None,
    }
    done = ec_training.pause_window(_lines(PAUSE_DONE), NOW)
    assert done["active"] is False
    assert done["phase"] is None
    assert done["last_result"]["verdict"] == "ok"


def test_summarize_tool_keeps_last_run_details():
    summary = ec_training.summarize_tool("ec_mtp_train.log", _lines(TRAIN), NOW)
    assert summary["tool"] == "ec_mtp_train"
    assert summary["result"]["fields"]["verdict"] == "OK"
    assert [d["event"] for d in summary["details"]] == ["eval", "cost"]
    assert summary["details"][0]["p4"] == "0.3043"
    assert summary["progress"]["running"] is False
    assert summary["progress"]["stale"] is False


def test_progress_running_and_stale():
    summary = ec_training.summarize_tool("ec_mtp_data.log", _lines(DATA), NOW)
    progress = summary["progress"]
    assert progress["fields"]["done"] == "23"
    assert progress["age_s"] == 3.0
    assert progress["running"] is True
    assert progress["stale"] is False
    later = datetime(2026, 12, 16, 23, 17, 0)
    assert (
        ec_training.summarize_tool("ec_mtp_data.log", _lines(DATA), later)["progress"][
            "stale"
        ]
        is True
    )
    abandoned = datetime(2026, 12, 18, 0, 0, 0)
    assert (
        ec_training.summarize_tool("ec_mtp_data.log", _lines(DATA), abandoned)[
            "progress"
        ]["stale"]
        is False
    )
    closed = DATA + "ts=2026-12-16T23:15:00 event=result verdict=ok\n"
    finished = ec_training.summarize_tool("ec_mtp_data.log", _lines(closed), later)
    assert finished["progress"]["running"] is False
    assert finished["progress"]["stale"] is False


def test_tool_without_progress_or_result_is_skipped():
    assert (
        ec_training.summarize_tool(
            "ec_x.log", ["ts=2026-12-16T23:00:00 event=sample n=1"], NOW
        )
        is None
    )


def test_tail_lines_drops_cut_first_line(tmp_path):
    path = tmp_path / "ec_t.log"
    path.write_text("aaaaaaaaaa\nbbb\nccc\n")
    assert ec_training.tail_lines(path, max_bytes=6) == ["ccc"]
    assert ec_training.tail_lines(path) == ["aaaaaaaaaa", "bbb", "ccc"]


def _write_logs(log_dir, queue_dir):
    log_dir.mkdir()
    (log_dir / "ec_pause_window.log").write_text(PAUSE_ACTIVE)
    (log_dir / "ec_mtp_train.log").write_text(TRAIN)
    (log_dir / "ec_mtp_data.log").write_text(DATA)
    (log_dir / "ec_quiet.log").write_text("ts=2026-12-16T23:00:00 event=sample n=1\n")
    (log_dir / "server.log").write_text("not ours\n")
    for name, hours in (("ec_recent_bench.log", 1), ("ec_old_bench.log", 48)):
        path = log_dir / name
        path.write_text("ts=2026-12-16T22:00:00 event=result verdict=ok\n")
        mtime = NOW.timestamp() - hours * 3600
        os.utime(path, (mtime, mtime))
    paused = queue_dir / "a-queue" / "queue" / "PAUSED"
    paused.parent.mkdir(parents=True)
    paused.write_text("2026-12-16 23:06:34 W2 window\n")
    return (paused, queue_dir / "b-queue" / "queue" / "PAUSED")


def test_collect(tmp_path):
    queues = _write_logs(tmp_path / "logs", tmp_path)
    state = ec_training.collect(tmp_path / "logs", queues, [], NOW)
    assert state["pause_window"]["active"] is True
    assert state["current"] == "ec_mtp_data"
    assert [t["tool"] for t in state["tools"]] == [
        "ec_mtp_data",
        "ec_mtp_train",
        "ec_recent_bench",
    ]
    assert state["served"] == {"state": "training", "loaded": []}
    assert state["queues"] == [
        {"queue": "a-queue", "paused": True, "note": "2026-12-16 23:06:34 W2 window"},
        {"queue": "b-queue", "paused": False, "note": None},
    ]
    loaded = ec_training.collect(tmp_path / "logs", queues, ["gemma"], NOW)
    assert loaded["served"] == {"state": "loaded", "loaded": ["gemma"]}


def test_endpoint(tmp_path, monkeypatch):
    queues = _write_logs(tmp_path / "logs", tmp_path)
    monkeypatch.setattr(ec_training, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(ec_training, "QUEUE_PAUSED", queues)
    monkeypatch.setattr(ec_training, "_loaded_model_ids", lambda: [])
    app = FastAPI()
    app.include_router(ec_training.router)
    resp = TestClient(app).get("/admin/api/ec-training")
    assert resp.status_code == 200
    body = resp.json()
    assert body["pause_window"]["phase"] == "run"
    assert body["current"] == "ec_mtp_data"
    assert body["served"]["state"] == "training"
    assert body["tools"][1]["details"][1]["s_step"] == "0.0136"
