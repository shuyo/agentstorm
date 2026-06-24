"""F11c: user_interrupt (M-2) + challenge/go_wild emission (L-5)."""
import asyncio
import random

import pytest

from brainstorm.llm import FakeAdapter
from brainstorm.personas import load_presets
from brainstorm.session import BrainstormSession, SessionAgent, default_bid_factory
from brainstorm.web.session_manager import SessionManager

VALID_REASONS = {"user_stop", "turn_limit", "idea_exhaustion", "natural_closure", "energy_decay", "goal_achieved"}


def _agents(ids):
    presets = {p.id: p for p in load_presets()}
    return [SessionAgent(agent_id=f"agent-{i}", persona=presets[i], adapter=FakeAdapter(canned_text=f"{i}の発言"))
            for i in ids]


def _session(agents, iq, on_turn, turn_limit=10):
    return BrainstormSession(
        agents=agents, turn_limit=turn_limit, theme="テスト", rng=random.Random(0),
        bid_factory=default_bid_factory, enable_termination_scoring=False,
        interrupt_queue=iq, on_turn=on_turn,
    )


async def test_stop_interrupt_ends_session_with_user_stop_and_closing():
    iq = asyncio.Queue()
    seen = []

    def on_turn(ev):
        seen.append(ev.turn.agent_id)
        if ev.turn_index == 2:
            iq.put_nowait({"interrupt_type": "stop"})

    result = await _session(_agents(["P-01", "P-05"]), iq, on_turn, turn_limit=10).run()
    assert result.termination_reason == "user_stop"
    assert result.turns[-1].turn_id == 2          # stopped at the turn-3 boundary
    assert result.closing_turns                    # graceful closing ran (spec §5-6)


async def test_redirect_interrupt_emits_a_challenge_directive():
    iq = asyncio.Queue()
    directives = []

    def on_turn(ev):
        directives.append(ev.decision.directive)
        if ev.turn_index == 1:
            iq.put_nowait({"interrupt_type": "redirect", "text": "それ本当に正しい？反論して"})

    await _session(_agents(["P-01", "P-05"]), iq, on_turn, turn_limit=5).run()
    assert "challenge" in directives  # digested from the 反論 cue (L-5)


async def test_inject_persona_then_nudge_forces_the_new_agent_to_speak():
    iq = asyncio.Queue()
    speakers = []
    injected = _agents(["P-09"])[0]

    def on_turn(ev):
        speakers.append(ev.turn.agent_id)
        if ev.turn_index == 1:
            iq.put_nowait({"interrupt_type": "inject_persona", "agent": injected})
        if ev.turn_index == 2:
            iq.put_nowait({"interrupt_type": "nudge", "text": "あなたの番です", "target_agent": "agent-P-09"})

    result = await _session(_agents(["P-01", "P-05"]), iq, on_turn, turn_limit=4).run()
    assert speakers[2] == "agent-P-09"  # seated by inject, forced to speak by nudge
    assert any(t.agent_id == "agent-P-09" for t in result.turns)


async def test_slow_down_interrupt_does_not_break_the_session():
    iq = asyncio.Queue()
    iq.put_nowait({"interrupt_type": "slow_down"})
    result = await _session(_agents(["P-01", "P-05"]), iq, lambda ev: None, turn_limit=4).run()
    assert len(result.turns) == 4
    assert result.termination_reason in VALID_REASONS


# -- manager wiring ---------------------------------------------------------

async def test_manager_send_interrupt_stop_ends_running_session(tmp_path):
    mgr = SessionManager(tmp_path)
    assert mgr.send_interrupt("nope", {"interrupt_type": "stop"}) is False  # unknown -> False

    mgr.start("x", "テーマ", _agents(["P-01", "P-05"]), "fake", turn_limit=20,
              bid_factory=default_bid_factory, enable_termination_scoring=False)
    assert mgr.send_interrupt("x", {"interrupt_type": "stop"}) is True  # queued before first turn

    backlog, q = mgr.subscribe("x")
    while q is not None:
        ev = await q.get()
        if ev["type"] in ("done", "error"):
            break
    assert mgr.get_status("x") == "stopped"
