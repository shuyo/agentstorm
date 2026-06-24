"""F11b: persona listing, recommendation, and setup options on POST /api/sessions."""
import asyncio
import sys

import pytest
from httpx import ASGITransport, AsyncClient

from brainstorm.web.app import app

BASE_URL = "http://test"


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    import brainstorm.web.app  # noqa: F401
    sys.modules["brainstorm.web.app"].configure_sessions_dir(str(tmp_path))
    yield


def _client():
    return AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL)


async def _wait_done(client, sid, tries=500):
    for _ in range(tries):
        body = (await client.get(f"/api/sessions/{sid}")).json()
        if body.get("status") in ("done", "stopped", "error"):
            return body
        await asyncio.sleep(0)
    raise AssertionError("session did not finish")


async def test_list_personas_shape_and_include_critics_filter():
    async with _client() as client:
        all_p = (await client.get("/api/personas")).json()
        base = (await client.get("/api/personas?include_critics=false")).json()
    assert len(all_p) == 19 and len(base) == 16
    for p in all_p:
        assert set(p.keys()) == {"id", "name", "summary", "value_tags", "critic_mode"}
    assert all(not p["critic_mode"] for p in base)


async def test_recommend_returns_four_distinct_plus_unmet_notice():
    async with _client() as client:
        body = (await client.post("/api/sessions/recommend", json={"theme": "コスパ重視の時短サービス"})).json()
    rec = body["recommended"]
    ids = [p["id"] for p in rec]
    assert len(rec) == 4 and len(set(ids)) == 4
    notice = body["unmet_notice"]
    if notice is not None:
        assert notice["persona_id"] not in ids
        assert notice["reason"]


async def test_recommend_varies_by_theme_not_always_first_four():
    """Heuristic recommendation must be theme-sensitive, not a constant P-01..P-04 prefix."""
    async with _client() as client:
        a = (await client.post("/api/sessions/recommend", json={"theme": "高齢者向けの地域交通サービス"})).json()
        b = (await client.post("/api/sessions/recommend", json={"theme": "Z世代向けSNSマーケティング"})).json()
    ids_a = [p["id"] for p in a["recommended"]]
    ids_b = [p["id"] for p in b["recommended"]]
    assert a["mode"] == "heuristic"
    assert ids_a != ["P-01", "P-02", "P-03", "P-04"]  # no longer the trivial prefix
    assert ids_a != ids_b  # different themes -> different recommendations
    # same theme is stable (deterministic)
    async with _client() as client:
        a2 = (await client.post("/api/sessions/recommend", json={"theme": "高齢者向けの地域交通サービス"})).json()
    assert [p["id"] for p in a2["recommended"]] == ids_a


async def test_recommend_uses_llm_when_provider_configured(monkeypatch):
    import brainstorm.web.app  # noqa: F401
    app_module = sys.modules["brainstorm.web.app"]
    monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:9/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")

    class FakeJudge:
        async def complete(self, messages):
            return '{"recommended": ["P-12","P-08","P-13","P-05"], ' \
                   '"unmet": {"persona_id": "P-17", "reason": "コスト視点が不足"}}'

    monkeypatch.setattr(app_module, "build_adapter", lambda config: FakeJudge())
    async with _client() as client:
        body = (await client.post("/api/sessions/recommend", json={"theme": "新規アプリ"})).json()
    assert body["mode"] == "llm"
    assert [p["id"] for p in body["recommended"]] == ["P-12", "P-08", "P-13", "P-05"]
    assert body["unmet_notice"]["persona_id"] == "P-17"


async def test_recommend_falls_back_to_heuristic_on_llm_parse_failure(monkeypatch):
    import brainstorm.web.app  # noqa: F401
    app_module = sys.modules["brainstorm.web.app"]
    monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:9/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")

    class BadJudge:
        async def complete(self, messages):
            return "not json at all"

    monkeypatch.setattr(app_module, "build_adapter", lambda config: BadJudge())
    async with _client() as client:
        body = (await client.post("/api/sessions/recommend", json={"theme": "新規アプリ"})).json()
    assert body["mode"] == "heuristic"
    assert len({p["id"] for p in body["recommended"]}) == 4


async def test_start_session_honors_persona_ids():
    async with _client() as client:
        sid = (await client.post("/api/sessions", json={
            "theme": "テーマ", "turn_limit": 4, "persona_ids": ["P-01", "P-05"]})).json()["session_id"]
        done = await _wait_done(client, sid)
    speakers = {t["agent_id"] for t in done["turns"]}
    assert speakers <= {"agent-P-01", "agent-P-05"}


async def test_get_session_exposes_participant_persona_info():
    """Output screen needs participant info (name/occupation/tags), not just turns."""
    async with _client() as client:
        sid = (await client.post("/api/sessions", json={
            "theme": "テーマ", "turn_limit": 3, "persona_ids": ["P-01", "P-05"]})).json()["session_id"]
        await _wait_done(client, sid)
        body = (await client.get(f"/api/sessions/{sid}")).json()
    parts = body["participants"]
    assert {p["id"] for p in parts} == {"P-01", "P-05"}
    for p in parts:
        assert p["name"] and p["summary"] and p["occupation"]
        assert "value_tags" in p and "critic_mode" in p


async def test_add_dynamic_persona_in_fake_mode_does_not_seat_a_fifth():
    async with _client() as client:
        sid = (await client.post("/api/sessions", json={
            "theme": "テーマ", "turn_limit": 3, "add_dynamic_persona": True})).json()["session_id"]
        done = await _wait_done(client, sid)
    assert done["status"] == "done"
    assert not any(t["agent_id"].startswith("agent-P-dynamic") for t in done["turns"])


def test_llm_config_honors_model_override():
    app_module = sys.modules["brainstorm.web.app"]
    assert app_module._llm_config(None) is None          # no env, no override
    cfg = app_module._llm_config("my-model")
    assert cfg is not None and cfg["model"] == "my-model" and cfg["provider"] == "openai"
