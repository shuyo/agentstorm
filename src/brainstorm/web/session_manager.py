"""Session lifecycle + live event streaming for the web UI (F11a).

A brainstorm session runs as a background asyncio task. Its observer callbacks
(on_turn / on_eval_round / on_convergence_round) are formatted into JSON events,
appended to a per-session ring of buffered events, and fanned out to every
subscribed WebSocket queue. A (re)connecting client first replays the buffer,
then receives live events -- so refresh and multiple tabs work.

Completed sessions are persisted to disk (sessions/{id}.json) so the dashboard
shows past brainstorms across restarts (running tasks are memory-only).

This module deliberately holds NO FastAPI types -- it is plain asyncio so it can
be unit-tested without the web stack.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from brainstorm.session import BrainstormSession, SessionAgent, SessionResult, TurnEvent


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _participant_dto(agent: SessionAgent) -> dict:
    p = agent.persona
    return {"agent_id": agent.agent_id, "id": p.id, "name": p.name, "summary": p.summary,
            "value_tags": list(p.value_tags), "critic_mode": p.critic_mode,
            "occupation": p.basic.occupation}


def format_turn_event(ev: TurnEvent, agents_by_id: dict[str, SessionAgent], model: str) -> dict:
    """Per-turn WS payload: enrich the Turn with stance / facilitator decision / model."""
    stance = next((b.stance for b in ev.bids if b.agent_id == ev.decision.next_speaker), None)
    agent = agents_by_id.get(ev.turn.agent_id)
    return {
        "type": "turn",
        "turn_index": ev.turn_index,
        "phase": ev.phase,
        "agent_id": ev.turn.agent_id,
        "agent_name": agent.persona.name if agent else ev.turn.agent_id,
        "stance": stance,
        "directive": ev.decision.directive,
        "nudge": ev.decision.nudge,
        "facilitator_reason": ev.decision.reason,
        "text": ev.turn.original_text,
        "model": model,
    }


class SessionManager:
    """Owns running session tasks, their event buffers/subscribers, and disk persistence."""

    def __init__(self, sessions_dir: str | Path) -> None:
        self._dir = Path(sessions_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._live: dict[str, dict[str, Any]] = {}

    # -- paths / persistence -------------------------------------------------

    def _path(self, session_id: str) -> Path:
        return self._dir / f"{session_id}.json"

    def _persist(self, session_id: str, rec: dict[str, Any]) -> None:
        result: SessionResult | None = rec.get("result")
        payload = {
            "id": session_id,
            "theme": rec["theme"],
            "created_at": rec["created_at"],
            "personas": rec["personas"],
            "participants": rec.get("participants", []),
            "status": rec["status"],
            "model": rec["model"],
            "termination_reason": result.termination_reason if result else None,
            "result": result.model_dump() if result else None,
            # Cached expensive LLM artifacts (extraction, idea tree) so the result
            # screen doesn't recompute them on every view (see get/set_cached).
            "cache": rec.get("cache", {}),
        }
        self._path(session_id).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _load_persisted(self, session_id: str) -> dict[str, Any] | None:
        path = self._path(session_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    # -- artifact cache (extraction / idea tree / ...) -----------------------

    def get_cached(self, session_id: str, kind: str) -> dict[str, Any] | None:
        """Cached {mode, data} artifact of `kind` for a finished session, or None."""
        rec = self._live.get(session_id)
        if rec is not None and rec.get("cache", {}).get(kind):
            return rec["cache"][kind]
        data = self._load_persisted(session_id)
        if data and data.get("cache", {}).get(kind):
            return data["cache"][kind]
        return None

    def set_cached(self, session_id: str, kind: str, mode: str, data: dict[str, Any]) -> None:
        """Store an artifact so repeat views return instantly (memory + disk)."""
        entry = {"mode": mode, "data": data}
        rec = self._live.get(session_id)
        if rec is not None:
            rec.setdefault("cache", {})[kind] = entry
            self._persist(session_id, rec)
            return
        # Persisted-only session (e.g. after a restart): patch the file in place.
        disk = self._load_persisted(session_id)
        if disk is not None:
            disk.setdefault("cache", {})[kind] = entry
            self._path(session_id).write_text(
                json.dumps(disk, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    # -- lifecycle -----------------------------------------------------------

    def start(
        self,
        session_id: str,
        theme: str,
        agents: list[SessionAgent],
        model: str,
        make_agent=None,
        prepare=None,
        **session_kwargs: Any,
    ) -> dict[str, Any]:
        """Create the session, launch its run() as a background task, and return the record.

        Returns IMMEDIATELY -- session construction (incl. any slow `prepare` step
        such as dynamic-persona generation) happens inside the background task, so
        the HTTP POST never blocks on an LLM call. The Live screen sees `status`
        events for each prep/turn step in the meantime.

        `make_agent(persona_id) -> SessionAgent | None` lets inject_persona interrupts
        seat a new participant with a properly-wired adapter (built by the web layer).
        `prepare(emit_status) -> list[SessionAgent]` (optional, async) runs before the
        session starts and may return extra agents to seat (e.g. a generated 5th persona).
        """
        agents_by_id = {a.agent_id: a for a in agents}
        interrupt_queue: asyncio.Queue = asyncio.Queue()
        rec: dict[str, Any] = {
            "id": session_id,
            "theme": theme,
            "created_at": _now_iso(),
            "personas": [a.persona.name for a in agents],
            "participants": [_participant_dto(a) for a in agents],
            "model": model,
            "status": "running",
            "current_turn": 0,
            "current_phase": None,
            "event_buffer": [],
            "subscribers": set(),
            "interrupt_queue": interrupt_queue,
            "make_agent": make_agent,
            "agents_by_id": agents_by_id,
            "result": None,
            "task": None,
        }
        self._live[session_id] = rec

        def on_turn(ev: TurnEvent) -> None:
            rec["current_turn"] = ev.turn_index
            rec["current_phase"] = ev.phase
            self._emit(rec, format_turn_event(ev, rec["agents_by_id"], model))

        def on_eval_round(r: Any) -> None:
            self._emit(rec, {
                "type": "eval_round", "at_turn": r.at_turn,
                "featured": list(r.featured_turn_ids), "discarded": list(r.discarded_turn_ids),
            })

        def on_convergence_round(r: Any) -> None:
            self._emit(rec, {
                "type": "convergence_round", "round_index": r.round_index, "at_turn": r.at_turn,
                "candidates": list(r.candidates), "survivors": list(r.survivors),
                "eliminated": list(r.eliminated),
            })

        def on_status(text: str) -> None:
            self._emit(rec, {"type": "status", "text": text})

        async def build_and_run() -> None:
            seated = list(agents)
            try:
                if prepare is not None:
                    extra = await prepare(on_status)
                    for a in extra or []:
                        seated.append(a)
                        rec["agents_by_id"][a.agent_id] = a
                        if a.persona.name not in rec["personas"]:
                            rec["personas"].append(a.persona.name)
                            rec.setdefault("participants", []).append(_participant_dto(a))
            except Exception as exc:  # noqa: BLE001 -- prep failure surfaces to the client
                rec["status"] = "error"
                self._emit(rec, {"type": "error", "message": f"準備中にエラー: {exc}"})
                return
            session = BrainstormSession(
                agents=seated, theme=theme, interrupt_queue=interrupt_queue,
                on_turn=on_turn, on_eval_round=on_eval_round,
                on_convergence_round=on_convergence_round, on_status=on_status,
                **session_kwargs,
            )
            await self._run(session_id, rec, session)

        rec["task"] = asyncio.create_task(build_and_run())
        return rec

    def send_interrupt(self, session_id: str, msg: dict) -> bool:
        """Queue a user_interrupt for a running session (§5-6). Returns False if not running.

        For inject_persona, the new SessionAgent is built here via the session's
        make_agent factory (so it gets a real adapter) and its name is tracked, and
        also recorded in agents_by_id so live turn events show the right name.
        """
        rec = self._live.get(session_id)
        if rec is None or rec["status"] != "running":
            return False
        itype = msg.get("interrupt_type")
        if itype == "inject_persona":
            make_agent = rec.get("make_agent")
            agent = make_agent(msg.get("persona_id")) if make_agent else None
            if agent is None:
                return False
            rec["agents_by_id"][agent.agent_id] = agent
            if agent.persona.name not in rec["personas"]:
                rec["personas"].append(agent.persona.name)
                rec.setdefault("participants", []).append(_participant_dto(agent))
            msg = {**msg, "agent": agent}
        rec["interrupt_queue"].put_nowait(msg)
        return True

    async def _run(self, session_id: str, rec: dict[str, Any], session: BrainstormSession) -> None:
        try:
            result = await session.run()
            rec["result"] = result
            rec["status"] = "stopped" if result.termination_reason == "user_stop" else "done"
            if result.facilitator_closing:
                self._emit(rec, {"type": "closing", "text": result.facilitator_closing, "agent_id": None})
            for ct in result.closing_turns:
                self._emit(rec, {"type": "closing", "text": ct.original_text, "agent_id": ct.agent_id})
            total = result.turns[-1].turn_id if result.turns else 0
            self._emit(rec, {"type": "terminated", "reason": result.termination_reason, "total_turns": total})
            self._emit(rec, {"type": "done", "session_id": session_id})
            self._persist(session_id, rec)
        except Exception as exc:  # noqa: BLE001 -- surface any failure to the client
            rec["status"] = "error"
            self._emit(rec, {"type": "error", "message": str(exc)})

    def _emit(self, rec: dict[str, Any], event: dict) -> None:
        # `status` events are ephemeral progress text -- fan out live but do NOT
        # buffer them (no replay value, and they would bloat the backlog).
        if event.get("type") != "status":
            rec["event_buffer"].append(event)
        for q in list(rec["subscribers"]):
            q.put_nowait(event)

    # -- subscription (WebSocket) -------------------------------------------

    def subscribe(self, session_id: str) -> tuple[list[dict], "asyncio.Queue | None"]:
        """Return (backlog, live_queue). live_queue is None if the session is not running
        (the backlog already contains the terminal 'done'/'error')."""
        rec = self._live.get(session_id)
        if rec is None:
            return [], None
        # Snapshot + register with NO await in between so no event is missed/duped.
        backlog = list(rec["event_buffer"])
        if rec["status"] == "running":
            q: asyncio.Queue = asyncio.Queue()
            rec["subscribers"].add(q)
            return backlog, q
        return backlog, None

    def unsubscribe(self, session_id: str, q: "asyncio.Queue") -> None:
        rec = self._live.get(session_id)
        if rec is not None:
            rec["subscribers"].discard(q)

    # -- queries (REST) ------------------------------------------------------

    def _summary(self, rec: dict[str, Any]) -> dict:
        result: SessionResult | None = rec.get("result")
        total = result.turns[-1].turn_id if (result and result.turns) else rec.get("current_turn", 0)
        return {
            "id": rec["id"], "theme": rec["theme"], "created_at": rec["created_at"],
            "personas": rec["personas"], "status": rec["status"], "model": rec.get("model"),
            "current_turn": rec.get("current_turn", 0), "current_phase": rec.get("current_phase"),
            "total_turns": total,
        }

    def list_sessions(self) -> list[dict]:
        """Live records first, then persisted-on-disk sessions not currently in memory."""
        out = [self._summary(rec) for rec in self._live.values()]
        seen = {rec["id"] for rec in self._live.values()}
        for path in self._dir.glob("*.json"):
            data = self._load_persisted(path.stem)
            if data is None or data["id"] in seen:
                continue
            res = data.get("result") or {}
            turns = res.get("turns") or []
            out.append({
                "id": data["id"], "theme": data["theme"], "created_at": data["created_at"],
                "personas": data["personas"], "status": data["status"], "model": data.get("model"),
                "current_turn": (turns[-1]["turn_id"] if turns else 0),
                "current_phase": None,
                "total_turns": (turns[-1]["turn_id"] if turns else 0),
            })
        out.sort(key=lambda s: s["created_at"], reverse=True)
        return out

    def get_participants(self, session_id: str) -> list[dict]:
        rec = self._live.get(session_id)
        if rec is not None and rec.get("participants"):
            return rec["participants"]
        data = self._load_persisted(session_id)
        return (data or {}).get("participants", [])

    def get_status(self, session_id: str) -> str | None:
        rec = self._live.get(session_id)
        if rec is not None:
            return rec["status"]
        data = self._load_persisted(session_id)
        return data["status"] if data else None

    def get_result(self, session_id: str) -> SessionResult | None:
        """The completed SessionResult (from memory or disk), or None if still running/unknown."""
        rec = self._live.get(session_id)
        if rec is not None and rec.get("result") is not None:
            return rec["result"]
        data = self._load_persisted(session_id)
        if data and data.get("result"):
            return SessionResult.model_validate(data["result"])
        return None
