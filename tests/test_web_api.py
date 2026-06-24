import asyncio

import pytest
from httpx import ASGITransport, AsyncClient

from brainstorm.web.app import app

BASE_URL = "http://test"


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Fake-adapter mode + a tmp session store per test."""
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    import sys

    import brainstorm.web.app  # noqa: F401
    sys.modules["brainstorm.web.app"].configure_sessions_dir(str(tmp_path))
    yield


def _client():
    return AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL)


async def _wait_done(client, session_id, tries=500):
    for _ in range(tries):
        body = (await client.get(f"/api/sessions/{session_id}")).json()
        if body.get("status") in ("done", "stopped", "error"):
            return body
        await asyncio.sleep(0)
    raise AssertionError("session did not finish in time")


async def test_health_endpoint_returns_ok():
    async with _client() as client:
        response = await client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_root_serves_static_frontend():
    async with _client() as client:
        response = await client.get("/")
    assert response.status_code == 200
    assert "agentstorm" in response.text


async def test_start_session_returns_id_immediately_then_runs_in_background():
    async with _client() as client:
        response = await client.post("/api/sessions", json={"theme": "リモートワークの未来", "turn_limit": 4})
        assert response.status_code == 201
        data = response.json()
        assert isinstance(data.get("session_id"), str) and data["session_id"]
        assert data["theme"] == "リモートワークの未来"
        assert data["status"] == "running"

        done = await _wait_done(client, data["session_id"])
        assert done["status"] == "done"
        assert len(done["turns"]) == 4
        assert done["termination_reason"] == "turn_limit"


async def test_start_session_uses_default_turn_limit_when_omitted():
    async with _client() as client:
        sid = (await client.post("/api/sessions", json={"theme": "テーマA"})).json()["session_id"]
        done = await _wait_done(client, sid)
    assert len(done["turns"]) == 6  # DEFAULT_TURN_LIMIT


async def test_start_session_rejects_blank_theme():
    async with _client() as client:
        response = await client.post("/api/sessions", json={"theme": "", "turn_limit": 3})
    assert response.status_code == 422


async def test_get_session_returns_full_turn_history_after_completion():
    async with _client() as client:
        sid = (await client.post("/api/sessions", json={"theme": "テーマB", "turn_limit": 3})).json()["session_id"]
        await _wait_done(client, sid)
        body = (await client.get(f"/api/sessions/{sid}")).json()
    assert len(body["turns"]) == 3
    assert body["termination_reason"] == "turn_limit"
    for turn in body["turns"]:
        assert turn["original_text"].strip()
        assert turn["compression_state"] == "raw"


async def test_list_sessions_includes_started_session_with_status():
    async with _client() as client:
        sid = (await client.post("/api/sessions", json={"theme": "テーマC", "turn_limit": 3})).json()["session_id"]
        await _wait_done(client, sid)
        listing = (await client.get("/api/sessions")).json()
    ids = {s["id"]: s for s in listing}
    assert sid in ids
    assert ids[sid]["status"] in ("done", "stopped")
    assert ids[sid]["theme"] == "テーマC"


async def test_get_session_returns_404_for_unknown_session_id():
    async with _client() as client:
        response = await client.get("/api/sessions/does-not-exist")
    assert response.status_code == 404


async def test_export_flags_placeholder_mode_when_no_provider_configured():
    """H-1: no real provider -> valid shape but flagged placeholder."""
    async with _client() as client:
        sid = (await client.post("/api/sessions", json={"theme": "テーマD", "turn_limit": 3})).json()["session_id"]
        await _wait_done(client, sid)
        resp = await client.get(f"/api/sessions/{sid}/export")
    assert resp.status_code == 200
    assert resp.headers["X-Extraction-Mode"] == "placeholder"
    assert set(resp.json().keys()) == {"ideas", "seeds", "insights", "session_meta"}


async def test_export_routes_through_llm_extractor_when_provider_configured(monkeypatch):
    """H-1: provider configured -> export calls extract_ideas_llm, header 'llm'."""
    import sys

    import brainstorm.web.app  # noqa: F401
    from brainstorm.extraction import extract_ideas

    app_module = sys.modules["brainstorm.web.app"]
    monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:9/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    captured = {}
    monkeypatch.setattr(app_module, "build_adapter", lambda config: ("ADAPTER", config))

    async def fake_extract_llm(adapter, result, theme, **kwargs):
        captured["adapter"] = adapter
        captured["theme"] = theme
        return extract_ideas(result)

    monkeypatch.setattr(app_module, "extract_ideas_llm", fake_extract_llm)

    async with _client() as client:
        # Start in fake mode first by NOT having env at start? Env is set now, so the
        # session itself would use build_adapter too -> our stub returns a tuple, not an
        # adapter. To keep the SESSION on FakeAdapter, start it before setting model.
        # Simpler: the session uses build_adapter(("ADAPTER",cfg)) which lacks .complete;
        # so run a fake-mode session by temporarily clearing model for the start call.
        monkeypatch.delenv("OPENAI_MODEL", raising=False)
        sid = (await client.post("/api/sessions", json={"theme": "テーマE", "turn_limit": 3})).json()["session_id"]
        await _wait_done(client, sid)
        monkeypatch.setenv("OPENAI_MODEL", "test-model")
        resp = await client.get(f"/api/sessions/{sid}/export")

    assert resp.status_code == 200
    assert resp.headers["X-Extraction-Mode"] == "llm"
    assert captured["adapter"][0] == "ADAPTER"
    assert captured["theme"] == "テーマE"


async def test_export_caches_llm_extraction_across_repeat_views(monkeypatch):
    """The result screen hits /export on every open; extraction must run only once."""
    import sys

    import brainstorm.web.app  # noqa: F401
    from brainstorm.extraction import extract_ideas

    app_module = sys.modules["brainstorm.web.app"]
    calls = {"n": 0}

    async def counting_extract_llm(adapter, result, theme, **kwargs):
        calls["n"] += 1
        return extract_ideas(result)

    monkeypatch.setattr(app_module, "extract_ideas_llm", counting_extract_llm)
    monkeypatch.setattr(app_module, "build_adapter", lambda config: "ADAPTER")

    async with _client() as client:
        sid = (await client.post("/api/sessions", json={"theme": "キャッシュ", "turn_limit": 3})).json()["session_id"]
        await _wait_done(client, sid)
        monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:9/v1")
        monkeypatch.setenv("OPENAI_MODEL", "test-model")
        r1 = await client.get(f"/api/sessions/{sid}/export")
        r2 = await client.get(f"/api/sessions/{sid}/export")
        r3 = await client.get(f"/api/sessions/{sid}/export", params={"format": "md"})

    assert r1.headers["X-Extraction-Mode"] == "llm"
    assert r2.headers["X-Extraction-Mode"] == "llm"  # served from cache
    assert calls["n"] == 1  # extraction ran exactly once despite 3 views
    assert r3.status_code == 200  # markdown view also reuses the cache
