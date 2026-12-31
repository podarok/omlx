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


ORGAN = {
    "tool_rev": "3",
    "args": {"run_id": "std-s0", "sham": False, "rank": 4, "gate": "relu", "standardize": True, "tools": "",
             "seed": 0, "max_change": 0.002},
    "train": {"n_params": 22532, "forks": 31},
    "verdict": "gate_failed",
    "summary": {"split": [
        {"split": "train", "forks": 31, "nonfork": 4613, "top1_base": 0.065, "top1_organ": 1.0, "change_rate": 0.005},
        {"split": "held", "forks": 11, "nonfork": 1000, "top1_base": 0.0, "top1_organ": 0.182, "change_rate": 0.004},
        {"split": "mcp", "forks": 5, "nonfork": 3000, "top1_base": 0.0, "top1_organ": 0.0, "change_rate": 0.0},
    ]},
}


ORGAN_WITH_FIRE = {
    "tool_rev": "3",
    "args": {"run_id": "fire-s0", "sham": False, "rank": 4, "gate": "relu", "standardize": True, "tools": "",
             "seed": 0, "max_change": 0.002, "max_fire": 0.02},
    "train": {"n_params": 22532, "forks": 31},
    "verdict": "ok",
    "summary": {"split": [
        {"split": "train", "forks": 31, "nonfork": 4613, "top1_base": 0.065, "top1_organ": 1.0,
         "change_rate": 0.005, "fire_rate": 0.99},
        {"split": "held", "forks": 11, "nonfork": 1000, "top1_base": 0.0, "top1_organ": 0.5,
         "change_rate": 0.001, "fire_rate": 0.04},
        {"split": "mcp", "forks": 5, "nonfork": 3000, "top1_base": 0.0, "top1_organ": 0.2,
         "change_rate": 0.0, "fire_rate": 0.0},
    ]},
}


def test_organs(tmp_path):
    import json

    heads = tmp_path / "heads"
    (heads / "cortex-std-s0").mkdir(parents=True)
    (heads / "cortex-std-s0" / "organ.json").write_text(json.dumps(ORGAN))
    (heads / "cortex-fire-s0").mkdir(parents=True)
    (heads / "cortex-fire-s0" / "organ.json").write_text(json.dumps(ORGAN_WITH_FIRE))
    (heads / "cortex-broken").mkdir()
    (heads / "cortex-broken" / "organ.json").write_text("{not json")
    (heads / "other").mkdir()
    rows = {r["run"]: r for r in ec_training.organs(heads)}
    assert set(rows) == {"std-s0", "fire-s0"}
    r = rows["std-s0"]
    assert r["verdict"] == "gate_failed" and r["standardize"] and r["tools"] == "all"
    assert r["splits"]["held"]["top1_organ"] == 0.182
    # held-out change = non-train splits weighted by non-fork positions: 0.004*1000 / 4000
    assert r["change_heldout"] == 0.001
    assert r["fire_heldout"] is None and r["max_fire"] is None
    rf = rows["fire-s0"]
    # held-out fire ignores train (0.99) and weights non-train splits by nonfork: 0.04*1000 / 4000
    assert rf["fire_heldout"] == 0.01 and rf["max_fire"] == 0.02
    assert ec_training.organs(tmp_path / "missing") == []
    state = ec_training.collect(tmp_path / "logs", (), [], NOW, heads)
    assert {o["run"] for o in state["organs"]} == {"std-s0", "fire-s0"}


def test_organs_live_endpoint():
    app = FastAPI()
    app.include_router(ec_training.router)
    body = TestClient(app).get("/admin/api/ec-training/organs-live").json()
    assert body["organs"] == [] and body["note"]
    splash = {"organs": {"positions_seen": 300, "positions_fired": 250, "requests": 2,
                         "requests_with_fire": 1, "request_positions": 200, "request_positions_fired": 3,
                         "loaded": [{"run": "w7-std-s0", "mode": "observe", "input": "standardized",
                                     "positions_seen": 300, "positions_fired": 3}],
                         "recent": [{"request": 5, "positions": 100, "fired": 3, "overlapped": False}]}}
    live = ec_training.live_organs([{"model": "x"}, splash])
    # shares come from real requests, not the warmup-inclusive totals
    assert live["positions_seen"] == 200 and live["positions_fired"] == 3
    assert live["organs"][0]["mode"] == "observe" and live["recent"][0]["fired"] == 3
    assert ec_training.live_organs([{"organs": {"loaded": []}}])["note"]
    # Clear: counters restart from zero, recent drops requests that ended before the clear
    splash["organs"]["since_unix_ms"] = 1000
    splash["organs"]["recent"][0]["ended_unix_ms"] = 1
    ec_training.clear_organ_stats([splash])
    zero = ec_training.live_organs([splash])
    assert zero["positions_seen"] == 0 and zero["requests"] == 0 and zero["recent"] == []
    splash["organs"].update(request_positions=260, request_positions_fired=5, requests=3)
    after = ec_training.live_organs([splash])
    assert after["positions_seen"] == 60 and after["positions_fired"] == 2 and after["requests"] == 1
    # a restarted engine (new since_unix_ms) counts from its own zero, the old baseline is ignored
    splash["organs"]["since_unix_ms"] = 2000
    assert ec_training.live_organs([splash])["positions_seen"] == 260
    ec_training._ORGAN_BASE.clear()


def test_organs_live_stacked():
    """Two organs in one engine: each row has its own fires, share and requests; Clear zeroes them per organ."""
    ec_training._ORGAN_BASE.clear()
    splash = {"organs": {"since_unix_ms": 1000, "positions_seen": 1000, "positions_fired": 30, "requests": 4,
                         "requests_with_fire": 3, "request_positions": 900, "request_positions_fired": 25,
                         "loaded": [{"run": "o1", "mode": "apply", "positions_seen": 1000, "positions_fired": 20,
                                     "requests_with_fire": 3},
                                    {"run": "o2", "mode": "apply", "positions_seen": 1000, "positions_fired": 10,
                                     "requests_with_fire": 1}],
                         "recent": []}}
    rows = {r["run"]: r for r in ec_training.live_organs([splash])["organs"]}
    assert rows["o1"]["positions_fired"] == 20 and rows["o1"]["fire_rate"] == 0.02
    assert rows["o2"]["positions_fired"] == 10 and rows["o2"]["requests_with_fire"] == 1
    ec_training.clear_organ_stats([splash])
    rows = {r["run"]: r for r in ec_training.live_organs([splash])["organs"]}
    assert rows["o1"]["positions_fired"] == 0 and rows["o1"]["fire_rate"] is None and rows["o2"]["requests_with_fire"] == 0
    splash["organs"]["positions_seen"] = 1500
    splash["organs"]["loaded"][1].update(positions_fired=15, requests_with_fire=2)
    rows = {r["run"]: r for r in ec_training.live_organs([splash])["organs"]}
    assert rows["o2"]["positions_fired"] == 5 and rows["o2"]["fire_rate"] == 0.01 and rows["o2"]["requests_with_fire"] == 1
    assert rows["o1"]["positions_fired"] == 0 and rows["o1"]["positions_seen"] == 500
    # a restarted engine ignores the old per-organ baseline
    splash["organs"]["since_unix_ms"] = 2000
    assert {r["run"]: r for r in ec_training.live_organs([splash])["organs"]}["o2"]["positions_fired"] == 15
    ec_training._ORGAN_BASE.clear()


def test_drafter_live():
    """Splash's draft module: accepted shares behind its tokens and elsewhere; Clear zeroes, a new engine starts anew."""
    assert ec_training.live_drafter([{"organs": {}}, {"draft_adapter": None}]) is None
    a = {"file": "uk.adapter", "rank": 224, "tokens": 1639, "since_unix_ms": 1000,
         "corrected": {"judged": 200, "accepted": 108}, "plain": {"judged": 0, "accepted": 0}}
    live = ec_training.live_drafter([{"draft_adapter": a}])
    assert live["corrected"] == {"judged": 200, "accepted": 108, "blocks": None, "rate": 0.54, "in_a_row": None}
    assert live["plain"]["rate"] is None and live["modules"] == []
    assert (live["file"], live["rank"], live["tokens"]) == ("uk.adapter", 224, 1639)
    ec_training.clear_organ_stats([{"draft_adapter": a}])
    a = {**a, "corrected": {"judged": 210, "accepted": 114}}
    live = ec_training.live_drafter([{"draft_adapter": a}])["corrected"]
    assert (live["judged"], live["accepted"], live["rate"]) == (10, 6, 0.6)
    assert ec_training.live_drafter([{"draft_adapter": {**a, "since_unix_ms": 2000}}])["corrected"]["judged"] == 210
    ec_training._DRAFTER_BASE.clear()


def test_drafter_modules_live():
    """Each module of a draft adapter apart, with how many drafts in a row were right; Clear zeroes them too."""
    def adapter(uk, other):
        rows = [dict(zip(("judged", "accepted", "blocks"), n)) for n in (uk, other)]
        return {"draft_adapter": {
            "file": "two.adapter", "rank": 224, "tokens": 9, "since_unix_ms": 1000,
            "corrected": {k: rows[0][k] + rows[1][k] for k in rows[0]},
            "plain": {"judged": 0, "accepted": 0, "blocks": 0},
            "modules": [{"name": "uk", "tokens": 4, **rows[0]}, {"name": "", "tokens": 5, **rows[1]}]}}

    first = adapter((100, 60, 40), (0, 0, 0))
    uk, other = ec_training.live_drafter([first])["modules"]
    assert (uk["name"], uk["tokens"], uk["rate"], uk["in_a_row"]) == ("uk", 4, 0.6, 1.5)
    assert (other["name"], other["rate"], other["in_a_row"]) == (None, None, None)
    ec_training.clear_organ_stats([first])
    live = ec_training.live_drafter([adapter((110, 68, 44), (20, 15, 5))])
    assert [m["judged"] for m in live["modules"]] == [10, 20]
    assert live["modules"][0]["in_a_row"] == 2.0 and live["corrected"]["in_a_row"] == 23 / 9
    ec_training._DRAFTER_BASE.clear()


def test_first_token_live():
    """Reading alone and the wait for memory; Clear zeroes them, a restarted engine counts from its start."""
    def status(requests, tokens, read, memory):
        parts = {"own_prefill": read, "claim_wait": memory, "decode": 500.0}
        return [{"metrics": {"prefill_input_tokens": tokens, "prefill_wall_ms": read,
                             "ttft_parts_ms": {k: {"total": v, "samples": requests} for k, v in parts.items()}}}]

    assert ec_training.live_first_token([{}, {"metrics": {}}]) is None
    live = ec_training.live_first_token(status(2, 800, 2000.0, 7500.0))
    assert live == {"requests": 2, "read_tps": 400.0, "memory_wait_seconds": 3.75, "memory_wait_share": 0.75}
    ec_training.clear_organ_stats(status(2, 800, 2000.0, 7500.0))
    assert ec_training.live_first_token(status(2, 800, 2000.0, 7500.0))["read_tps"] is None
    assert ec_training.live_first_token(status(3, 1300, 3000.0, 7500.0))["read_tps"] == 500.0
    assert ec_training.live_first_token(status(1, 100, 1000.0, 0.0))["read_tps"] == 100.0
    ec_training._FIRST_TOKEN_BASE.clear()


def test_experts_live():
    """The load of experts a decode cycle, one and two requests counted apart; Clear zeroes it."""
    def status(one, two, load, routed, read):
        decode = {"routed": routed, "read": read, "prefetched": 0, "read_ahead": 0, "read_bytes": read * 10,
                  "host_steps": {"work_ms": {"total": load}}}
        return [{"streamed_experts": {"decode": decode}, "metrics": {"decode_cycle_ms": load * 4},
                 "scheduler": {"decode_batches_by_width": {"b1": one, "b2": two}}}]

    assert ec_training.live_experts([{}, {"streamed_experts": None}]) is None
    live = ec_training.live_experts(status(60, 40, 1200.0, 1000, 20))
    assert (live["cycles"], live["joint_cycles"], live["load_ms_a_cycle"], live["load_share"]) == (100, 40, 12.0, 0.25)
    assert live["hit_rate"] == 0.98
    ec_training.clear_organ_stats(status(60, 40, 1200.0, 1000, 20))
    assert ec_training.live_experts(status(60, 40, 1200.0, 1000, 20))["load_ms_a_cycle"] is None
    assert ec_training.live_experts(status(60, 50, 1500.0, 1200, 20))["load_ms_a_cycle"] == 30.0
    assert ec_training.live_experts(status(10, 0, 50.0, 100, 0))["load_ms_a_cycle"] == 5.0
    ec_training._EXPERTS_BASE.clear()


class _Reply:
    status_code, is_success = 200, True

    def json(self):
        return {"choices": [{"text": "x"}]}


class _FakeSplash:
    """The Splash engine as the dump route uses it: active requests, its client, outside_requests."""

    def __init__(self, active=0):
        self._repo_id, self.active, self.sent, self.during = "gemma", active, [], []
        self._client = self

    def benchmark_endpoint(self):
        return {}

    def has_active_requests(self):
        return self.active > 0

    def active_request_count(self):
        return self.active

    def outside_requests(self):
        import contextlib

        @contextlib.contextmanager
        def counted():
            self.active += 1
            yield
            self.active -= 1
        return counted()

    async def post(self, path, json, timeout):
        self.sent.append((path, json))
        self.during.append(self.active)
        return _Reply()


def test_dump_body_passes_only_prompt_and_ec_dump():
    body = ec_training.dump_body({"prompt": [1, 2], "ec_dump": {"path": "/a", "positions": [1]},
                                  "max_tokens": 99, "priority": "foreground", "model": "other"}, "gemma")
    assert body == {"model": "gemma", "prompt": [1, 2], "max_tokens": 1, "temperature": 0, "priority": "background",
                    "ec_dump": {"path": "/a", "positions": [1]}}
    for bad in ({"prompt": "text", "ec_dump": {"path": "/a"}}, {"prompt": [], "ec_dump": {"path": "/a"}},
                {"prompt": [1, -1], "ec_dump": {"path": "/a"}}, {"prompt": [1, True], "ec_dump": {"path": "/a"}},
                {"prompt": [1], "ec_dump": "/a"}, {"prompt": [1]}, []):
        assert ec_training.dump_body(bad, "gemma") is None, bad


def test_dump_endpoint(monkeypatch):
    app = FastAPI()
    app.include_router(ec_training.router)
    client = TestClient(app)
    ok = {"prompt": [1, 2, 3], "ec_dump": {"path": "/tmp/x.mtpd", "positions": [0, 2]}}
    monkeypatch.setattr(ec_training, "_splash_engine", lambda: None)
    r = client.post("/admin/api/ec-training/dump", json=ok)
    assert r.status_code == 409 and r.json()["state"] == "no_engine"
    busy = _FakeSplash(active=2)
    monkeypatch.setattr(ec_training, "_splash_engine", lambda: busy)
    r = client.post("/admin/api/ec-training/dump", json=ok)
    assert r.status_code == 409 and r.json() == {"state": "busy", "active": 2} and not busy.sent
    idle = _FakeSplash()
    monkeypatch.setattr(ec_training, "_splash_engine", lambda: idle)
    assert client.post("/admin/api/ec-training/dump", json={"prompt": "x"}).status_code == 400
    r = client.post("/admin/api/ec-training/dump", json=ok)
    assert r.status_code == 200 and r.json()["state"] == "done" and r.json()["reply"]["choices"][0]["text"] == "x"
    assert idle.sent == [("/v1/completions", ec_training.dump_body(ok, "gemma"))]
    # counted as active while it runs, released after
    assert idle.during == [1] and idle.active == 0
