"""F11d: mindmap graph, quality scorecard, and Markdown export endpoints."""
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


async def _start_done(client, **payload):
    payload.setdefault("theme", "テーマ")
    payload.setdefault("turn_limit", 4)
    sid = (await client.post("/api/sessions", json=payload)).json()["session_id"]
    for _ in range(500):
        body = (await client.get(f"/api/sessions/{sid}")).json()
        if body.get("status") in ("done", "stopped", "error"):
            return sid
        await asyncio.sleep(0)
    raise AssertionError("session did not finish")


async def test_mindmap_returns_false_when_convergence_off():
    """F18: the mind map is ALWAYS available (no longer gated on convergence)."""
    async with _client() as client:
        sid = await _start_done(client, converge=0, turn_limit=4)
        resp = await client.get(f"/api/sessions/{sid}/mindmap")
    assert resp.status_code == 200
    data = resp.json()
    assert data["has_convergence"] is False
    assert data["mode"] == "placeholder"  # fake mode -> deterministic tree
    roots = [n for n in data["nodes"] if n["kind"] == "root"]
    ideas = [n for n in data["nodes"] if n["kind"] == "idea"]
    assert len(roots) == 1 and len(ideas) == 4  # one node per turn (flat fallback)
    # every idea is connected (tree is connected to the theme root)
    assert {e["to"] for e in data["edges"]} == {n["id"] for n in ideas}


async def test_mindmap_tree_root_id_and_connectivity():
    async with _client() as client:
        sid = await _start_done(client, turn_limit=6)
        resp = await client.get(f"/api/sessions/{sid}/mindmap")
    data = resp.json()
    node_ids = {n["id"] for n in data["nodes"]}
    assert "__theme__" in node_ids
    # every edge endpoints reference real nodes (a valid graph)
    for e in data["edges"]:
        assert e["from"] in node_ids and e["to"] in node_ids


async def test_mindmap_uses_llm_tree_when_provider_configured(monkeypatch):
    import brainstorm.web.app  # noqa: F401
    from brainstorm.extraction import IdeaTree, IdeaTreeNode

    app_module = sys.modules["brainstorm.web.app"]

    async def fake_tree(adapter, result, theme, **kw):
        return IdeaTree(theme=theme, nodes=[
            IdeaTreeNode(id="n1", label="親案", detail="トップ", parent=None, source_turn=1),
            IdeaTreeNode(id="n2", label="子案", detail="派生", parent="n1", source_turn=2),
            IdeaTreeNode(id="n3", label="孫案", detail="さらに派生", parent="n2", source_turn=3),
        ])

    async with _client() as client:
        sid = await _start_done(client, turn_limit=4)
        monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:9/v1")
        monkeypatch.setenv("OPENAI_MODEL", "test-model")
        monkeypatch.setattr(app_module, "build_adapter", lambda config: "ADAPTER")
        monkeypatch.setattr(app_module, "extract_idea_tree_llm", fake_tree)
        r1 = await client.get(f"/api/sessions/{sid}/mindmap")
        # second view served from cache -> patch removed, still returns the tree
        monkeypatch.setattr(app_module, "extract_idea_tree_llm",
                            lambda *a, **k: (_ for _ in ()).throw(AssertionError("should be cached")))
        r2 = await client.get(f"/api/sessions/{sid}/mindmap")

    data = r1.json()
    assert data["mode"] == "llm"
    edges = {(e["from"], e["to"]) for e in data["edges"]}
    assert ("__theme__", "n1") in edges and ("n1", "n2") in edges and ("n2", "n3") in edges
    assert r2.json()["mode"] == "llm"  # cache hit, no recompute


async def test_mindmap_404_for_unknown_session():
    async with _client() as client:
        resp = await client.get("/api/sessions/nope/mindmap")
    assert resp.status_code == 404


async def test_quality_unavailable_in_fake_mode():
    async with _client() as client:
        sid = await _start_done(client)
        resp = await client.get(f"/api/sessions/{sid}/quality")
    assert resp.status_code == 200
    assert resp.json()["available"] is False
    assert resp.headers["X-Quality-Mode"] == "unavailable"


async def test_quality_routes_through_judge_when_provider_configured(monkeypatch):
    import brainstorm.web.app  # noqa: F401
    from brainstorm.session import SessionQualityReport

    app_module = sys.modules["brainstorm.web.app"]
    captured = {}

    async def fake_eval(adapter, turns, theme, profiles):
        captured["theme"] = theme
        captured["profiles"] = profiles
        captured["n_turns"] = len(turns)
        return SessionQualityReport(
            naturalness=4, idea_generation=5, theme_relevance=3, persona_fidelity=4,
            overall_comment="ok", improvement_suggestions=["もっと反論を"],
        )

    monkeypatch.setattr(app_module, "evaluate_session_quality", fake_eval)

    async with _client() as client:
        sid = await _start_done(client)  # session runs in fake mode (no env yet)
        monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:9/v1")
        monkeypatch.setenv("OPENAI_MODEL", "test-model")
        monkeypatch.setattr(app_module, "build_adapter", lambda config: "JUDGE")
        resp = await client.get(f"/api/sessions/{sid}/quality")

    assert resp.status_code == 200
    body = resp.json()
    assert body["available"] is True
    assert body["average_score"] == 4.0
    assert body["naturalness"] == 4 and body["persona_fidelity"] == 4
    assert body["improvement_suggestions"] == ["もっと反論を"]
    assert resp.headers["X-Quality-Mode"] == "llm"
    assert captured["theme"] == "テーマ"
    assert captured["n_turns"] >= 1
    # profiles map agent_id -> persona description for persona_fidelity scoring
    assert all(k.startswith("agent-") for k in captured["profiles"])


async def test_markdown_export_renders_sections_and_transcript():
    async with _client() as client:
        sid = await _start_done(client, turn_limit=4)
        resp = await client.get(f"/api/sessions/{sid}/export", params={"format": "md"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/markdown")
    md = resp.text
    assert md.startswith("# ブレインストーミング結果")
    assert "## アイデア" in md
    assert "## トランスクリプト" in md
    assert "turn1 [" in md  # transcript includes turn lines


async def test_json_export_still_default_without_format():
    async with _client() as client:
        sid = await _start_done(client, turn_limit=3)
        resp = await client.get(f"/api/sessions/{sid}/export")
    assert resp.status_code == 200
    assert set(resp.json().keys()) == {"ideas", "seeds", "insights", "session_meta"}
