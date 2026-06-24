"""F18: branching idea-tree extraction (extract_idea_tree_llm + parse + fallback)."""
import pytest

from brainstorm.extraction import (
    build_deterministic_tree,
    extract_idea_tree_llm,
    parse_tree_strict,
)
from brainstorm.extraction.extractor import ExtractionParseError
from brainstorm.llm import FakeAdapter
from brainstorm.session.models import SessionResult, Turn


def _result(n=3):
    turns = [Turn(turn_id=i, agent_id=f"agent-{i}", original_text=f"アイデア{i}の発言",
                  token_count_original=10) for i in range(1, n + 1)]
    return SessionResult(turns=turns, termination_reason="turn_limit")


def test_tree_prompt_requests_japanese_output():
    from brainstorm.extraction.tree import build_tree_messages
    msgs = build_tree_messages(_result(2), "テーマ")
    user = msgs[-1]["content"]
    assert "日本語" in user  # guard against the LLM emitting English labels


def test_parse_tree_strict_builds_parent_child_graph():
    raw = ('{"nodes": [{"id": "a", "label": "親", "parent": null},'
           '{"id": "b", "label": "子", "parent": "a"},'
           '{"id": "c", "label": "孫", "parent": "b"}]}')
    tree = parse_tree_strict(raw, "テーマ")
    g = tree.graph()
    edges = {(e["from"], e["to"]) for e in g["edges"]}
    assert ("__theme__", "a") in edges and ("a", "b") in edges and ("b", "c") in edges
    depth = {n["id"]: n.get("depth") for n in g["nodes"] if n["kind"] == "idea"}
    assert depth["a"] == 1 and depth["b"] == 2 and depth["c"] == 3


def test_parse_tree_strips_fence_and_coerces_parent_sentinels():
    raw = '```json\n{"nodes": [{"id": "x", "label": "案", "parent": "root"}]}\n```'
    tree = parse_tree_strict(raw, "T")
    assert tree.nodes[0].parent is None  # "root" -> top-level


def test_parse_tree_strict_raises_on_garbage():
    with pytest.raises(ExtractionParseError):
        parse_tree_strict("not json", "T")
    with pytest.raises(ExtractionParseError):
        parse_tree_strict('{"nodes": []}', "T")


def test_unresolved_parent_is_reparented_to_theme():
    raw = '{"nodes": [{"id": "a", "label": "案", "parent": "ghost"}]}'
    g = parse_tree_strict(raw, "T").graph()
    assert ("__theme__", "a") in {(e["from"], e["to"]) for e in g["edges"]}


def test_deterministic_tree_is_flat_and_connected():
    tree = build_deterministic_tree(_result(4), "テーマ")
    assert len(tree.nodes) == 4
    assert all(n.parent is None for n in tree.nodes)  # flat fallback
    g = tree.graph()
    assert all(e["from"] == "__theme__" for e in g["edges"])


async def test_extract_idea_tree_llm_parses_fake_json():
    adapter = FakeAdapter(canned_text=(
        '{"nodes": [{"id": "p", "label": "親案", "parent": null, "source_turn": 1},'
        '{"id": "c", "label": "子案", "parent": "p", "source_turn": 2}]}'))
    tree = await extract_idea_tree_llm(adapter, _result(2), "テーマ")
    assert [n.id for n in tree.nodes] == ["p", "c"]
    assert tree.nodes[1].parent == "p"


def test_tree_is_capped_and_stays_connected():
    """Over-generated trees (e.g. 49 nodes from 16 turns) are pruned but stay connected."""
    from brainstorm.extraction.tree import MAX_TREE_NODES
    # a chain of 50 nodes n0 -> n1 -> ... -> n49
    items = ['{"id": "n0", "label": "根案", "parent": null}']
    items += [f'{{"id": "n{i}", "label": "案{i}", "parent": "n{i-1}"}}' for i in range(1, 50)]
    raw = '{"nodes": [' + ",".join(items) + "]}"
    tree = parse_tree_strict(raw, "T")
    assert len(tree.nodes) == MAX_TREE_NODES
    ids = {n.id for n in tree.nodes}
    # every kept node's parent is also kept (connected tree, no orphans)
    for n in tree.nodes:
        assert n.parent is None or n.parent in ids


async def test_extract_idea_tree_llm_falls_back_on_bad_json():
    seen = {}
    adapter = FakeAdapter(canned_text="ぜんぜんJSONじゃない")
    tree = await extract_idea_tree_llm(
        adapter, _result(3), "テーマ",
        on_fallback=lambda reason, raw: seen.update(reason=reason))
    assert "reason" in seen  # fallback surfaced
    assert len(tree.nodes) == 3  # deterministic flat tree
