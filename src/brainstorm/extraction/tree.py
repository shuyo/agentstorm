"""F18: branching idea-tree extraction for the mind-map view.

A flat idea list does not feel like brainstorming -- in a real session ideas
branch: a proposal spawns refinements, counter-proposals, and offshoots
(children and grandchildren). This module asks the LLM to reorganise the whole
transcript into a TREE of ideas (theme -> top-level directions -> derivations ->
leaves), so the Web UI can draw a genuine mind map.

It is always available for any finished session (no convergence mode required).
When no LLM provider is configured, a deterministic fallback produces a valid
(if shallow) tree so the endpoint never fails.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from brainstorm.extraction.extractor import (
    ExtractionParseError,
    _is_truncated_json,
    _strip_fence,
)
from brainstorm.session.models import SessionResult

if TYPE_CHECKING:
    from collections.abc import Callable

    from brainstorm.llm import LLMAdapter, Message

_TREE_MAX_TOKENS_LADDER: tuple[int, ...] = (16384, 32768, 65536)

# Hard cap on rendered nodes -- a readable mind map, not an exhaustive dump. The
# LLM sometimes over-decomposes (e.g. 49 nodes from 16 turns); we prune to the
# shallowest MAX_TREE_NODES while keeping the tree connected.
MAX_TREE_NODES = 24


def _cap_nodes(nodes: list["IdeaTreeNode"], max_n: int) -> list["IdeaTreeNode"]:
    """Keep at most max_n nodes via breadth-first traversal from the top level, so
    the result stays a connected tree (a kept node's parent is always kept)."""
    if len(nodes) <= max_n:
        return nodes
    by_id = {n.id: n for n in nodes}
    children: dict[str | None, list[IdeaTreeNode]] = {}
    for n in nodes:
        parent = n.parent if (n.parent in by_id and n.parent != n.id) else None
        children.setdefault(parent, []).append(n)
    kept: list[IdeaTreeNode] = []
    queue = list(children.get(None, []))
    while queue and len(kept) < max_n:
        node = queue.pop(0)
        kept.append(node)
        queue.extend(children.get(node.id, []))
    kept_ids = {n.id for n in kept}
    for n in kept:
        if n.parent and n.parent not in kept_ids:
            n.parent = None  # safety: re-root if its parent got pruned
    return kept


class IdeaTreeNode(BaseModel):
    id: str = Field(min_length=1)
    label: str = Field(min_length=1)          # short title for the node
    detail: str = ""                          # one-sentence elaboration
    parent: str | None = None                 # None = top-level (hangs off the theme root)
    source_turn: int | None = None


class IdeaTree(BaseModel):
    theme: str
    nodes: list[IdeaTreeNode] = []

    def graph(self) -> dict:
        """A {nodes, edges} graph for cytoscape, rooted at the theme.

        Parent references that don't resolve are re-parented to the theme root so
        the graph is always a connected tree. `depth` is provided for layout/coloring.
        """
        by_id = {n.id: n for n in self.nodes}
        graph_nodes = [{"id": "__theme__", "label": self.theme, "kind": "root", "depth": 0}]
        edges = []

        def depth_of(node: IdeaTreeNode, _seen: set[str] | None = None) -> int:
            _seen = _seen or set()
            if node.parent is None or node.parent not in by_id or node.id in _seen:
                return 1
            _seen.add(node.id)
            return 1 + depth_of(by_id[node.parent], _seen)

        for n in self.nodes:
            graph_nodes.append({
                "id": n.id, "label": n.label, "kind": "idea",
                "detail": n.detail, "depth": depth_of(n),
                "source_turn": n.source_turn,
            })
            parent = n.parent if (n.parent in by_id and n.parent != n.id) else None
            edges.append({"from": parent or "__theme__", "to": n.id})
        return {"nodes": graph_nodes, "edges": edges}


def build_tree_messages(result: SessionResult, theme: str) -> list["Message"]:
    transcript = "\n".join(
        f"turn{t.turn_id} [{t.agent_id}]: {t.original_text}" for t in result.turns
    )
    system = (
        "あなたはブレインストーミングの記録を構造化するファシリテーターです。"
        "出てきたアイデアを、派生関係にもとづくツリー（木構造）に整理します。"
    )
    user = (
        f"以下はテーマ「{theme}」のブレインストーミング全記録です。\n\n"
        f"{transcript}\n\n"
        "アイデアを親子のツリーに整理してください。ルールは次の通り:\n"
        "  - 最上位（parent=null）は大きな方向性・着眼点に絞り、3〜6個まで。\n"
        "  - それ以外のアイデアは必ずいずれかの親にぶら下げ、発展・具体化・反証・派生は"
        "その元アイデアを parent に持つ子にする。\n"
        "  - 階層は2〜4段（子・孫・ひ孫）を積極的に作り、横並びの羅列を避ける。\n"
        "  - 重複・言い換えは1ノードにまとめる。雑談やノイズは除外。\n"
        "  - ノード総数はおおむね20以下に収める（似た案は統合）。\n"
        "  - label は15字以内の短い見出し、detail は1文の補足。\n"
        "  - label・detail は必ず日本語で書くこと（英語やローマ字にしない）。\n\n"
        'JSONのみで出力: {"nodes": [{"id": "n1", "label": "...", "detail": "...", '
        '"parent": null, "source_turn": 3}, {"id": "n2", "label": "...", "parent": "n1"}, ...]}'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_tree_strict(raw: str, theme: str) -> IdeaTree:
    """Parse an LLM tree response into IdeaTree. Raises ExtractionParseError on failure."""
    try:
        data = json.loads(_strip_fence(raw))
    except (json.JSONDecodeError, ValueError) as exc:
        raise ExtractionParseError(f"tree JSON parse failed: {exc}") from exc
    raw_nodes = data.get("nodes") if isinstance(data, dict) else None
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ExtractionParseError("tree response has no 'nodes' list")

    nodes: list[IdeaTreeNode] = []
    seen: set[str] = set()
    for rn in raw_nodes:
        if not isinstance(rn, dict):
            continue
        nid = str(rn.get("id") or "").strip()
        label = str(rn.get("label") or "").strip()
        if not nid or not label or nid in seen:
            continue
        parent = rn.get("parent")
        if isinstance(parent, str):
            parent = parent.strip()
            if parent.lower() in ("", "null", "none", "root", "theme"):
                parent = None
        elif parent is not None:
            parent = None
        st = rn.get("source_turn")
        st = st if isinstance(st, int) else None
        seen.add(nid)
        nodes.append(IdeaTreeNode(id=nid, label=label[:60],
                                  detail=str(rn.get("detail") or "")[:200],
                                  parent=parent, source_turn=st))
    if not nodes:
        raise ExtractionParseError("tree response yielded no valid nodes")
    return IdeaTree(theme=theme, nodes=_cap_nodes(nodes, MAX_TREE_NODES))


def build_deterministic_tree(result: SessionResult, theme: str) -> IdeaTree:
    """Always-valid fallback tree: one top-level node per turn (flat star).

    No LLM, so it cannot infer real branching -- it just guarantees the mind-map
    endpoint returns a connected tree without a provider.
    """
    nodes = [
        IdeaTreeNode(
            id=f"t{t.turn_id}",
            label=(t.original_text.strip()[:20] or f"turn{t.turn_id}"),
            detail=t.original_text.strip()[:200],
            parent=None,
            source_turn=t.turn_id,
        )
        for t in result.turns
    ]
    return IdeaTree(theme=theme, nodes=_cap_nodes(nodes, MAX_TREE_NODES))


async def extract_idea_tree_llm(
    adapter: "LLMAdapter",
    result: SessionResult,
    theme: str,
    on_fallback: "Callable[[str, str], None] | None" = None,
    complete_params: dict | None = None,
    max_tokens_ladder: tuple[int, ...] | None = None,
) -> IdeaTree:
    """LLM idea-tree extraction with a truncation-retry ladder and a deterministic
    fallback (so the mind-map is always renderable). `on_fallback(reason, raw)`
    fires when the strict parse fails and the fallback tree is used."""
    messages = build_tree_messages(result, theme)
    if complete_params is not None:
        attempts: list[dict] = [complete_params]
    else:
        ladder = max_tokens_ladder or _TREE_MAX_TOKENS_LADDER
        attempts = [{"response_format": {"type": "json_object"}, "max_tokens": mt} for mt in ladder]

    last_exc: ExtractionParseError | None = None
    last_raw = ""
    for i, params in enumerate(attempts):
        raw = await adapter.complete(messages, **params)
        last_raw = raw
        try:
            return parse_tree_strict(raw, theme)
        except ExtractionParseError as exc:
            last_exc = exc
            if i + 1 < len(attempts) and _is_truncated_json(raw):
                continue
            break

    if on_fallback is not None:
        on_fallback(str(last_exc), last_raw)
    return build_deterministic_tree(result, theme)
