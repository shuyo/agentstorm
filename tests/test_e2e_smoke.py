"""Closing E2E gate for the F1-F6 vertical slice.

Drives the public HTTP API (httpx.ASGITransport, in-process, no live network or
LLM credentials) through start -> run -> export and asserts the export JSON has
exactly the section 8-3 shape. As documented on F6 in feature_list.json, this
proves *pipeline wiring and shape* end-to-end through F1 (personas) -> F2 (fake
adapters) -> F3 (facilitator) -> F4 (session loop) -> F5 (API) -> extraction --
it intentionally does not and cannot assess extraction *quality* (that needs
live-LLM evaluation; see deferred F10-idea-extraction-quality).
"""
import asyncio

import pytest
from httpx import ASGITransport, AsyncClient

from brainstorm.web.app import app

BASE_URL = "http://test"


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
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


async def test_full_pipeline_start_run_export_yields_section_8_3_shape():
    async with _client() as client:
        start = await client.post("/api/sessions", json={"theme": "週末の過ごし方を変える新サービス", "turn_limit": 8})
        assert start.status_code == 201
        session_id = start.json()["session_id"]
        done = await _wait_done(client, session_id)
        assert len(done["turns"]) == 8

        export = await client.get(f"/api/sessions/{session_id}/export")

    assert export.status_code == 200
    body = export.json()

    # Top-level keys, exactly matching section 8-3
    assert set(body.keys()) == {"ideas", "seeds", "insights", "session_meta"}

    assert isinstance(body["ideas"], list)
    assert isinstance(body["seeds"], list)
    assert isinstance(body["insights"], list)
    assert all(isinstance(seed, str) and seed.strip() for seed in body["seeds"])

    for idea in body["ideas"]:
        assert set(idea.keys()) == {
            "id", "summary", "detail", "novelty", "feasibility", "coverage", "origin_stance", "sources",
        }
        assert idea["novelty"] in ("high", "mid", "low")
        assert idea["feasibility"] in ("high", "mid", "low")
        assert idea["origin_stance"] in ("agree", "disagree", "extend", "question", "wildcard")
        assert isinstance(idea["coverage"], int)
        assert idea["sources"], "every idea must cite at least one source turn"
        for source in idea["sources"]:
            assert set(source.keys()) == {"agent_id", "turn", "original_text"}
            assert source["original_text"].strip()

    for insight in body["insights"]:
        assert set(insight.keys()) == {"summary", "implication", "source_turn"}
        assert insight["summary"].strip()
        assert insight["implication"].strip()
        assert isinstance(insight["source_turn"], int)

    meta = body["session_meta"]
    assert set(meta.keys()) == {
        "total_ideas", "total_seeds", "most_generative_persona", "most_generative_stance", "suggested_next_theme",
    }
    assert meta["total_ideas"] == len(body["ideas"])
    assert meta["total_seeds"] == len(body["seeds"])
    assert meta["most_generative_stance"] in ("agree", "disagree", "extend", "question", "wildcard")
    assert meta["suggested_next_theme"].strip()
    assert "週末の過ごし方を変える新サービス" in meta["suggested_next_theme"]


async def test_export_of_unknown_session_returns_404():
    async with _client() as client:
        response = await client.get("/api/sessions/no-such-session/export")

    assert response.status_code == 404


async def test_pipeline_is_reproducible_for_repeated_runs_with_same_request():
    async with _client() as client:
        first_id = (await client.post("/api/sessions", json={"theme": "テーマ", "turn_limit": 5})).json()["session_id"]
        second_id = (await client.post("/api/sessions", json={"theme": "テーマ", "turn_limit": 5})).json()["session_id"]
        await _wait_done(client, first_id)
        await _wait_done(client, second_id)

        first_export = await client.get(f"/api/sessions/{first_id}/export")
        second_export = await client.get(f"/api/sessions/{second_id}/export")

    # Same shape and same counts each run (FakeAdapters + deterministic facilitator/extraction
    # default RNG make repeated identical requests produce the same structural shape).
    first_meta = first_export.json()["session_meta"]
    second_meta = second_export.json()["session_meta"]
    assert first_meta["total_ideas"] == second_meta["total_ideas"]
    assert first_meta["total_seeds"] == second_meta["total_seeds"]
