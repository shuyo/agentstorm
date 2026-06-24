"""F11a: SessionManager streaming/persistence + the /ws endpoint."""
import sys
from pathlib import Path

import pytest
from starlette.testclient import TestClient

import brainstorm.web.app  # noqa: F401  (ensure submodule import; package re-exports `app`)
from brainstorm.llm import FakeAdapter

app_module = sys.modules["brainstorm.web.app"]
from brainstorm.personas import load_presets
from brainstorm.session import SessionAgent, default_bid_factory
from brainstorm.web.session_manager import SessionManager

_STANCES = {"agree", "disagree", "extend", "question", "wildcard"}


def _agents(n):
    return [
        SessionAgent(agent_id=f"agent-{p.id}", persona=p, adapter=FakeAdapter(canned_text=f"{p.name}の発言"))
        for p in load_presets()[:n]
    ]


def _start(manager, sid, **kw):
    manager.start(sid, "テーマ", _agents(2), "fake", turn_limit=4,
                  bid_factory=default_bid_factory, enable_termination_scoring=False, **kw)


async def _drain(manager, sid):
    backlog, q = manager.subscribe(sid)
    events = list(backlog)
    if q is not None:
        while True:
            ev = await q.get()
            events.append(ev)
            if ev["type"] in ("done", "error"):
                break
    return events


async def test_manager_streams_enriched_turn_events_then_done(tmp_path):
    mgr = SessionManager(tmp_path)
    _start(mgr, "s1")
    events = await _drain(mgr, "s1")

    turns = [e for e in events if e["type"] == "turn"]
    assert len(turns) == 4
    t = turns[0]
    assert t["agent_name"] and t["stance"] in _STANCES
    assert t["directive"] and t["facilitator_reason"] and t["model"] == "fake"
    assert events[-1]["type"] == "done"
    assert any(e["type"] == "terminated" for e in events)


async def test_manager_streams_status_events_but_excludes_them_from_replay(tmp_path):
    """Live subscribers get per-step 'status' progress text; the replay backlog omits them."""
    mgr = SessionManager(tmp_path)
    _start(mgr, "s-status")
    events = await _drain(mgr, "s-status")

    statuses = [e for e in events if e["type"] == "status"]
    assert statuses, "expected at least one live status event"
    assert any("発言を考えています" in e["text"] for e in statuses)
    assert any("次の発言者" in e["text"] for e in statuses)

    # A late subscriber replaying the finished session sees NO buffered status events.
    backlog, q = mgr.subscribe("s-status")
    assert q is None
    assert not [e for e in backlog if e["type"] == "status"]


async def test_prepare_hook_seats_extra_agent_before_run(tmp_path):
    """A `prepare` coroutine runs inside the task and can seat extra participants."""
    extra = SessionAgent(
        agent_id="agent-P-dynamic-01", persona=load_presets()[5],
        adapter=FakeAdapter(canned_text="5人目の発言"),
    )
    seen_status = []

    async def prepare(emit_status):
        emit_status("参加者を生成しています…")
        seen_status.append(True)
        return [extra]

    mgr = SessionManager(tmp_path)
    mgr.start("s-prep", "テーマ", _agents(2), "fake", turn_limit=4,
              bid_factory=default_bid_factory, enable_termination_scoring=False, prepare=prepare)
    events = await _drain(mgr, "s-prep")

    assert seen_status == [True]
    assert any(e["type"] == "status" and "参加者を生成" in e["text"] for e in events)
    # the injected 5th persona name is tracked and can speak
    assert load_presets()[5].name in mgr._live["s-prep"]["personas"]


async def test_manager_replays_full_history_to_a_late_subscriber(tmp_path):
    mgr = SessionManager(tmp_path)
    _start(mgr, "s2")
    await _drain(mgr, "s2")  # run to completion first

    backlog, q = mgr.subscribe("s2")  # subscribe AFTER it finished
    assert q is None  # not running -> no live queue
    types = [e["type"] for e in backlog]
    assert types.count("turn") == 4
    assert types[-1] == "done"


async def test_manager_persists_completed_session_and_reloads(tmp_path):
    mgr = SessionManager(tmp_path)
    _start(mgr, "s3")
    await _drain(mgr, "s3")

    assert (Path(tmp_path) / "s3.json").exists()
    fresh = SessionManager(tmp_path)  # cold manager, only disk
    listing = {s["id"]: s for s in fresh.list_sessions()}
    assert "s3" in listing and listing["s3"]["status"] == "done"
    result = fresh.get_result("s3")
    assert result is not None and len(result.turns) == 4


def test_ws_endpoint_accepts_inbound_interrupt_without_breaking_stream(tmp_path, monkeypatch):
    """F11c: the duplex WS handler accepts an inbound interrupt and still streams to done."""
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    app_module.configure_sessions_dir(str(tmp_path))
    with TestClient(app_module.app) as client:
        sid = client.post("/api/sessions", json={"theme": "WS割り込み", "turn_limit": 4}).json()["session_id"]
        with client.websocket_connect(f"/ws/{sid}") as ws:
            ws.send_json({"type": "interrupt", "interrupt_type": "slow_down"})
            saw_done = False
            for _ in range(200):
                ev = ws.receive_json()
                if ev["type"] in ("done", "error"):
                    saw_done = ev["type"] == "done"
                    break
    assert saw_done


def test_ws_endpoint_streams_turns_to_done(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    app_module.configure_sessions_dir(str(tmp_path))
    with TestClient(app_module.app) as client:
        sid = client.post("/api/sessions", json={"theme": "WSテスト", "turn_limit": 4}).json()["session_id"]
        with client.websocket_connect(f"/ws/{sid}") as ws:
            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] in ("done", "error"):
                    break
    turns = [e for e in events if e["type"] == "turn"]
    assert len(turns) == 4
    assert all(k in turns[0] for k in ("agent_name", "stance", "directive", "facilitator_reason", "model"))
    assert events[-1]["type"] == "done"
