"""FastAPI app for agentstorm (web UI backend).

F11a -- streaming foundation:
  GET  /api/health                     liveness
  POST /api/sessions                   start a brainstorm as a BACKGROUND task -> session_id
  GET  /api/sessions                   list past+running sessions (status + progress snapshot)
  GET  /api/sessions/{id}              session state / result
  WS   /ws/{id}                        live event stream (replay buffer then live)
  GET  /api/sessions/{id}/export       section-8-3 idea extraction (LLM when configured)

Sessions run as asyncio tasks via SessionManager; completed sessions are
persisted to disk. A real provider adapter is used when OPENAI_* env is set,
else FakeAdapter (so the API is exercisable without credentials). The static
frontend (web/) is mounted last. Interrupt handling and Screen 2/1 UIs come in
F11c / F11b.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from brainstorm.extraction import (
    ExtractionResult,
    build_deterministic_tree,
    extract_idea_tree_llm,
    extract_ideas,
    extract_ideas_llm,
)
from brainstorm.llm import FakeAdapter, LLMConfig, build_adapter
from brainstorm.personas import DynamicPersonaError, generate_dynamic_persona, load_presets
from brainstorm.session import SessionAgent, default_bid_factory, evaluate_session_quality
from brainstorm.web.session_manager import SessionManager

app = FastAPI(title="agentstorm")


@app.middleware("http")
async def _no_cache_static(request, call_next):
    """Tell browsers to revalidate static assets so an edited app.js/styles.css is
    picked up on the next load (they still get a 304 when unchanged)."""
    resp = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".js", ".css", ".html")):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


DEFAULT_PARTICIPANT_COUNT = 4
DEFAULT_TURN_LIMIT = 6

_DEFAULT_SESSIONS_DIR = os.environ.get(
    "BRAINSTORM_SESSIONS_DIR", str(Path.cwd() / ".sessions")
)
manager = SessionManager(_DEFAULT_SESSIONS_DIR)


def configure_sessions_dir(path: str) -> None:
    """(Re)point the session store -- used by tests to isolate to a tmp dir."""
    global manager
    manager = SessionManager(path)


class StartSessionRequest(BaseModel):
    theme: str = Field(min_length=1)
    turn_limit: int = Field(default=DEFAULT_TURN_LIMIT, ge=1, le=50)
    persona_ids: list[str] | None = None
    eval_interval: int = Field(default=0, ge=0)
    converge: int = Field(default=0, ge=0)
    add_dynamic_persona: bool = False
    compress: bool = False
    model: str | None = None  # optional single-model override (openai-compatible)
    seed: int | None = None
    # Default OFF: the auto-termination heuristics tend to close sessions at
    # arbitrary points, so by default a web session runs the full turn_limit.
    # Set True to re-enable the F9 weighted termination scoring + early closing.
    auto_terminate: bool = False


class RecommendRequest(BaseModel):
    theme: str = Field(min_length=1)


def _llm_config(model_override: str | None = None) -> LLMConfig | None:
    """Real OpenAI-compatible config from the override or env; None -> FakeAdapter."""
    model = model_override or os.environ.get("OPENAI_MODEL")
    if not model:
        return None
    return LLMConfig(
        provider="openai", model=model,
        base_url=os.environ.get("OPENAI_API_BASE"), api_key_env="OPENAI_API_KEY",
    )


def _persona_dto(p) -> dict:
    return {"id": p.id, "name": p.name, "summary": p.summary,
            "value_tags": list(p.value_tags), "critic_mode": p.critic_mode}


def _bigrams(text: str) -> set[str]:
    """Character bigrams of a string (ignoring whitespace) -- a tokenizer-free way to
    measure JP text overlap, since value_tags rarely appear verbatim in a theme."""
    s = "".join(text.split())
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else {s} if s else set()


def _persona_id_num(pid: str) -> int:
    m = re.search(r"(\d+)", pid)
    return int(m.group(1)) if m else 0


def _recommend_personas(theme: str, k: int = DEFAULT_PARTICIPANT_COUNT):
    """Deterministic recommendation: character-bigram overlap between the theme and
    each persona's searchable text (tags/occupation/summary/judgment), with a
    THEME-SEEDED tiebreak so zero-signal themes don't always return P-01..P-04.

    A heuristic fallback for when no LLM provider is configured; _recommend_personas_llm
    is preferred when one is (semantic relevance is not really lexical).
    """
    base = [p for p in load_presets() if not p.critic_mode]
    theme_bg = _bigrams(theme)
    seed = sum(ord(c) for c in theme) or 1

    def lex_score(p) -> int:
        hay = " ".join(list(p.value_tags) + [
            p.basic.occupation, p.name, p.summary,
            p.judgment.priority, p.judgment.change_attitude, p.judgment.risk_stance])
        return len(theme_bg & _bigrams(hay))

    def tiebreak(p) -> int:
        # deterministic per (theme, persona); varies the pick across themes
        return (seed * 31 + _persona_id_num(p.id) * 2654435761) % 100003

    ranked = sorted(base, key=lambda p: (-lex_score(p), tiebreak(p)))
    chosen = ranked[:k]
    notice = None
    for p in ranked[k:]:
        if lex_score(p) > 0:
            notice = {"persona_id": p.id, "name": p.name,
                      "reason": f"テーマに関連する視点（{'、'.join(p.value_tags[:2])}）も補完候補です"}
            break
    if notice is None:
        critics = [p for p in load_presets() if p.critic_mode]
        if critics:
            notice = {"persona_id": critics[0].id, "name": critics[0].name,
                      "reason": "批判・検証の視点（不足視点）を加えると議論が締まります"}
    return chosen, notice


async def _recommend_personas_llm(adapter, theme: str, k: int = DEFAULT_PARTICIPANT_COUNT):
    """LLM-based recommendation: ask the model to pick the k most relevant personas for
    the theme plus one 'unmet viewpoint'. Raises on parse failure so the caller can
    fall back to the deterministic heuristic."""
    base = [p for p in load_presets() if not p.critic_mode]
    by_id = {p.id: p for p in base}
    roster = "\n".join(
        f"- {p.id} {p.name}: {p.summary}（価値観: {'、'.join(p.value_tags)}）" for p in base
    )
    messages = [
        {"role": "system", "content": "あなたはブレインストーミングの参加者を選ぶファシリテーターです。"},
        {"role": "user", "content": (
            f"テーマ「{theme}」について多様な視点で議論するため、以下の候補から最も適切な"
            f"{k}名を選び、さらに『選ばなかったが補えると良い視点』を1名挙げてください。\n\n"
            f"候補:\n{roster}\n\n"
            f'JSONのみで出力: {{"recommended": ["P-XX", ...{k}件], '
            '"unmet": {"persona_id": "P-YY", "reason": "..."}}'
        )},
    ]
    raw = await adapter.complete(messages)
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", text).strip()
    data = json.loads(text)
    ids, chosen = data.get("recommended", []), []
    for pid in ids:
        if pid in by_id and by_id[pid] not in chosen:
            chosen.append(by_id[pid])
    if len(chosen) < k:  # backfill from the heuristic to guarantee k distinct
        for p in _recommend_personas(theme, k)[0]:
            if p not in chosen:
                chosen.append(p)
            if len(chosen) == k:
                break
    chosen = chosen[:k]
    notice = None
    u = data.get("unmet") or {}
    upid = u.get("persona_id")
    presets = {p.id: p for p in load_presets()}
    if upid in presets and presets[upid] not in chosen:
        notice = {"persona_id": upid, "name": presets[upid].name,
                  "reason": u.get("reason") or "補完候補"}
    return chosen, notice


def _select_personas(persona_ids: list[str] | None):
    presets = {p.id: p for p in load_presets()}
    if not persona_ids:
        return list(load_presets())[:DEFAULT_PARTICIPANT_COUNT]
    selected = []
    for pid in persona_ids:
        if pid not in presets:
            raise HTTPException(status_code=422, detail=f"unknown persona id {pid!r}")
        selected.append(presets[pid])
    return selected


def _build_session_agents(personas, config: LLMConfig | None) -> tuple[list[SessionAgent], str]:
    if config is not None:
        agents = [
            SessionAgent(agent_id=f"agent-{p.id}", persona=p, adapter=build_adapter(config))
            for p in personas
        ]
        return agents, config["model"]
    # Credential-free fallback: canned text, deterministic bids/no-scoring set by caller.
    agents = [
        SessionAgent(
            agent_id=f"agent-{p.id}", persona=p,
            adapter=FakeAdapter(canned_text=f"({p.name}視点での発言です。私の場合は{p.judgment.priority}を重視します。)"),
        )
        for p in personas
    ]
    return agents, "fake"


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/personas")
async def list_personas(include_critics: bool = True) -> list[dict]:
    return [_persona_dto(p) for p in load_presets(include_critics=include_critics)]


@app.post("/api/sessions/recommend")
async def recommend(payload: RecommendRequest) -> dict:
    config = _llm_config()
    mode = "heuristic"
    chosen = notice = None
    if config is not None:
        try:
            chosen, notice = await _recommend_personas_llm(build_adapter(config), payload.theme)
            mode = "llm"
        except Exception:  # noqa: BLE001 -- any LLM/parse failure -> deterministic fallback
            chosen = None
    if chosen is None:
        chosen, notice = _recommend_personas(payload.theme)
    return {"recommended": [_persona_dto(p) for p in chosen], "unmet_notice": notice, "mode": mode}


@app.post("/api/sessions", status_code=201)
async def start_session(payload: StartSessionRequest) -> dict:
    personas = _select_personas(payload.persona_ids)
    config = _llm_config(payload.model)
    agents, model = _build_session_agents(personas, config)

    # F7: optionally seat a generated 5th persona (only when a real LLM is available;
    # in fake mode generation can't produce valid JSON, so we keep the base set).
    # Runs as a `prepare` hook INSIDE the background task so the POST returns
    # immediately and the Live screen can show "参加者を生成しています…".
    prepare = None
    if payload.add_dynamic_persona and config is not None:
        async def prepare(emit_status):
            emit_status("参加者（5人目）を生成しています…")
            try:
                res = await generate_dynamic_persona(build_adapter(config), personas, payload.theme)
            except DynamicPersonaError:
                return []
            return [SessionAgent(
                agent_id=f"agent-{res.persona.id}", persona=res.persona,
                adapter=build_adapter(config),
            )]

    # Fake mode: plain-text adapters can't return bid JSON, so use the deterministic
    # placeholder bids. Auto-termination is OFF by default (run the full turn_limit);
    # opt in with auto_terminate to re-enable the F9 scoring + early closing.
    kwargs: dict = {"turn_limit": payload.turn_limit, "eval_interval": payload.eval_interval,
                    "convergence_target": payload.converge,
                    "enable_termination_scoring": payload.auto_terminate}
    if config is None:
        kwargs["bid_factory"] = default_bid_factory
    if payload.compress:
        kwargs["summarizer_adapter"] = build_adapter(config) if config is not None else FakeAdapter(canned_text="要約")
    if payload.seed is not None:
        kwargs["rng"] = random.Random(payload.seed)

    # Factory so inject_persona interrupts can seat a new agent with a real adapter.
    presets = {p.id: p for p in load_presets()}

    def make_agent(persona_id):
        p = presets.get(persona_id)
        if p is None:
            return None
        if config is not None:
            adapter = build_adapter(config)
        else:
            adapter = FakeAdapter(canned_text=f"({p.name}視点での発言です。私の場合は{p.judgment.priority}を重視します。)")
        return SessionAgent(agent_id=f"agent-{p.id}", persona=p, adapter=adapter)

    session_id = str(uuid.uuid4())
    manager.start(session_id, payload.theme, agents, model,
                  make_agent=make_agent, prepare=prepare, **kwargs)
    return {"session_id": session_id, "theme": payload.theme, "status": "running"}


@app.get("/api/sessions")
async def list_sessions() -> list[dict]:
    return manager.list_sessions()


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str) -> dict:
    result = manager.get_result(session_id)
    if result is not None:
        return {"status": manager.get_status(session_id),
                "participants": manager.get_participants(session_id), **result.model_dump()}
    status = manager.get_status(session_id)
    if status is None:
        raise HTTPException(status_code=404, detail="session not found")
    rec = manager._live.get(session_id, {})
    return {
        "status": status, "theme": rec.get("theme"),
        "participants": manager.get_participants(session_id),
        "current_turn": rec.get("current_turn", 0), "current_phase": rec.get("current_phase"),
        "turns": [],
    }


@app.websocket("/ws/{session_id}")
async def ws_session(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    backlog, queue = manager.subscribe(session_id)
    if not backlog and queue is None:
        await websocket.send_json({"type": "error", "message": "session not found"})
        await websocket.close()
        return
    for event in backlog:
        await websocket.send_json(event)
    if queue is None:
        await websocket.close()
        return

    async def pump_out() -> None:
        while True:
            event = await queue.get()
            await websocket.send_json(event)
            if event["type"] in ("done", "error"):
                return

    async def pump_in() -> None:
        # Inbound user_interrupt messages (§5-6). Ends when the client disconnects.
        while True:
            msg = await websocket.receive_json()
            if isinstance(msg, dict) and msg.get("type") == "interrupt":
                manager.send_interrupt(session_id, msg)

    out_task = asyncio.create_task(pump_out())
    in_task = asyncio.create_task(pump_in())
    try:
        await asyncio.wait({out_task, in_task}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in (out_task, in_task):
            t.cancel()
        manager.unsubscribe(session_id, queue)
        try:
            await websocket.close()
        except RuntimeError:
            pass


def _extraction_adapter():
    """Real provider adapter for LLM extraction if env-configured, else None (audit H-1)."""
    config = _llm_config()
    return build_adapter(config) if config is not None else None


async def _resolve_extraction(session_id: str, response: Response) -> tuple[ExtractionResult, str]:
    """Shared extraction path for JSON + Markdown export. Returns (extraction, theme)."""
    result = manager.get_result(session_id)
    if result is None:
        raise HTTPException(status_code=404, detail="session not found or not finished")
    rec = manager._live.get(session_id, {})
    theme = rec.get("theme") or _persisted_theme(session_id) or ""
    next_theme = f"「{theme}」を踏まえた次のブレストテーマ案" if theme else "次のブレストテーマ案"

    # Extraction is an expensive LLM pass over the whole transcript and the finished
    # session is immutable -- serve a cached result so re-opening the result screen is
    # instant instead of re-running extraction every time.
    cached = manager.get_cached(session_id, "extraction")
    if cached is not None:
        response.headers["X-Extraction-Mode"] = cached["mode"]
        return ExtractionResult.model_validate(cached["data"]), theme

    adapter = _extraction_adapter()
    if adapter is None:
        # Placeholder extraction is deterministic + instant; no need to cache it
        # (and caching it could mask a later provider becoming available).
        response.headers["X-Extraction-Mode"] = "placeholder"
        return extract_ideas(result, suggested_next_theme=next_theme), theme

    fell_back = False

    def _on_fallback(reason: str, raw: str) -> None:
        nonlocal fell_back
        fell_back = True

    extraction = await extract_ideas_llm(
        adapter, result, theme, suggested_next_theme=next_theme, on_fallback=_on_fallback
    )
    mode = "placeholder" if fell_back else "llm"
    manager.set_cached(session_id, "extraction", mode, extraction.model_dump())
    response.headers["X-Extraction-Mode"] = "placeholder" if fell_back else "llm"
    return extraction, theme


@app.get("/api/sessions/{session_id}/export")
async def export_session(
    session_id: str, response: Response, format: str = "json"
) -> ExtractionResult:
    extraction, theme = await _resolve_extraction(session_id, response)
    if format == "md":
        md = _extraction_to_markdown(extraction, theme, manager.get_result(session_id))
        return PlainTextResponse(md, media_type="text/markdown; charset=utf-8",
                                 headers=dict(response.headers))
    return extraction


def _persisted_theme(session_id: str) -> str | None:
    data = manager._load_persisted(session_id)
    return data.get("theme") if data else None


def _convergence_status(result) -> dict[str, str]:
    """turn_id -> 'alive'|'eliminated' overlay from F17 convergence, if present."""
    if result.convergence is None:
        return {}
    return {f"t{n.turn_id}": n.status for n in result.convergence.nodes}


@app.get("/api/sessions/{session_id}/mindmap")
async def session_mindmap(session_id: str, response: Response) -> dict:
    """Branching idea-tree mind map (F18). Always available for a finished session:
    an LLM reorganises the transcript into a parent/child tree when a provider is
    configured, else a deterministic flat tree. Cached so repeat views are instant.
    If convergence (F17) ran, survivor/eliminated status is overlaid per node."""
    result = manager.get_result(session_id)
    if result is None:
        raise HTTPException(status_code=404, detail="session not found or not finished")
    rec = manager._live.get(session_id, {})
    theme = rec.get("theme") or _persisted_theme(session_id) or ""

    cached = manager.get_cached(session_id, "tree")
    if cached is not None:
        graph, mode = cached["data"], cached["mode"]
    else:
        adapter = _extraction_adapter()
        if adapter is None:
            tree = build_deterministic_tree(result, theme)
            mode = "placeholder"
        else:
            fell = {"v": False}
            tree = await extract_idea_tree_llm(
                adapter, result, theme, on_fallback=lambda r, raw: fell.__setitem__("v", True))
            mode = "placeholder" if fell["v"] else "llm"
        graph = tree.graph()
        manager.set_cached(session_id, "tree", mode, graph)

    # Overlay F17 convergence survivor/eliminated status onto matching turn nodes.
    status = _convergence_status(result)
    if status:
        for n in graph["nodes"]:
            if n.get("source_turn") is not None and f"t{n['source_turn']}" in status:
                n["status"] = status[f"t{n['source_turn']}"]

    response.headers["X-Mindmap-Mode"] = mode
    return {"mode": mode, "has_convergence": result.convergence is not None, **graph}


def _agent_profiles(result) -> dict[str, str]:
    """agent_id -> short persona description, resolved from presets by id suffix."""
    presets = {p.id: p for p in load_presets()}
    profiles: dict[str, str] = {}
    for t in result.turns:
        aid = t.agent_id
        if aid in profiles:
            continue
        pid = aid[len("agent-"):] if aid.startswith("agent-") else aid
        p = presets.get(pid)
        profiles[aid] = p.summary if p else aid
    return profiles


@app.get("/api/sessions/{session_id}/quality")
async def session_quality(session_id: str, response: Response) -> dict:
    """F16 LLM-as-judge scorecard. Requires a real provider (OPENAI_* env);
    returns available=false (no scoring) in fake/credential-free mode."""
    result = manager.get_result(session_id)
    if result is None:
        raise HTTPException(status_code=404, detail="session not found or not finished")
    rec = manager._live.get(session_id, {})
    theme = rec.get("theme") or _persisted_theme(session_id) or ""

    adapter = _extraction_adapter()
    if adapter is None:
        response.headers["X-Quality-Mode"] = "unavailable"
        return {"available": False,
                "reason": "品質評価には実LLM（OPENAI_* env）が必要です。"}

    report = await evaluate_session_quality(adapter, result.turns, theme, _agent_profiles(result))
    response.headers["X-Quality-Mode"] = "llm"
    return {"available": True, "average_score": report.average_score, **report.model_dump()}


def _extraction_to_markdown(extraction: ExtractionResult, theme: str, result) -> str:
    """Render the section-8-3 extraction + transcript as a Markdown document."""
    L: list[str] = [f"# ブレインストーミング結果: {theme}", ""]
    m = extraction.session_meta
    L += ["## サマリー", "",
          f"- アイデア数: {m.total_ideas}",
          f"- 種(seed)数: {m.total_seeds}",
          f"- 最も生産的なペルソナ: {m.most_generative_persona}",
          f"- 最も生産的なスタンス: {m.most_generative_stance}",
          f"- 次のテーマ案: {m.suggested_next_theme}", ""]

    L += ["## アイデア", ""]
    for i in extraction.ideas:
        L += [f"### {i.summary}",
              f"- 新規性: {i.novelty} / 実現性: {i.feasibility} / 由来スタンス: {i.origin_stance}",
              f"- {i.detail}", ""]

    if extraction.seeds:
        L += ["## 種 (further exploration)", ""]
        L += [f"- {s}" for s in extraction.seeds] + [""]

    if extraction.insights:
        L += ["## インサイト", ""]
        for ins in extraction.insights:
            L += [f"- **{ins.summary}** — {ins.implication} (turn {ins.source_turn})"]
        L += [""]

    if result is not None and result.turns:
        L += ["## トランスクリプト", ""]
        for t in result.turns:
            L += [f"**turn{t.turn_id} [{t.agent_id}]**: {t.original_text}", ""]
        if result.suggested_next_theme:
            L += [f"_次テーマ: {result.suggested_next_theme}_", ""]

    return "\n".join(L)


# Static frontend (web/ at repo root). Mounted LAST so /api and /ws win.
_WEB_DIR = Path(__file__).resolve().parents[3] / "web"
if _WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_WEB_DIR), html=True), name="ui")
