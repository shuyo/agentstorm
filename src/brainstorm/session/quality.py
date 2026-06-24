"""F16 — Post-session quality evaluation (LLM-as-judge).

After a session finishes, an impartial judge LLM reads the whole transcript and
scores it on three axes (each 1-5) with a short comment, plus overall feedback
and concrete improvement suggestions:

  naturalness     会話としての自然さ（不自然な制御文の混入・自分語り・エコーがないか）
  idea_generation アイデアがどれだけ出せているか（具体性・多様性・発展）
  theme_relevance テーマにどれだけ即しているか（脱線・話題固着がないか）

This is a measurement tool, NOT part of the session run loop -- it's invoked
explicitly (e.g. `run_live_brainstorm.py --evaluate`) so quality changes can be
tracked across prompt iterations rather than eyeballed.

The judge response is parsed as JSON; on any parse/validation failure
`evaluate_session_quality` returns a report with score 0 on every axis and the
raw text in `overall_comment`, so callers never crash on a misbehaving judge.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from brainstorm.llm import LLMAdapter, Message
    from brainstorm.session.models import Turn

_AXES = ("naturalness", "idea_generation", "theme_relevance", "persona_fidelity")


class SessionQualityReport(BaseModel):
    """Judge's scorecard for a finished session. Scores are 1-5 (0 = parse failure)."""

    naturalness: int = Field(ge=0, le=5)
    naturalness_comment: str = ""
    idea_generation: int = Field(ge=0, le=5)
    idea_generation_comment: str = ""
    theme_relevance: int = Field(ge=0, le=5)
    theme_relevance_comment: str = ""
    # ペルソナ忠実度: 各発言者が自分の立場・職業・知識範囲に沿って喋れているか
    # (専門外の高度な専門用語を素人が使う等の「ペルソナ崩壊」を検出する軸)
    persona_fidelity: int = Field(default=0, ge=0, le=5)
    persona_fidelity_comment: str = ""
    overall_comment: str = ""
    improvement_suggestions: list[str] = []

    @property
    def parse_failed(self) -> bool:
        return all(getattr(self, axis) == 0 for axis in _AXES)

    @property
    def average_score(self) -> float:
        return round(sum(getattr(self, axis) for axis in _AXES) / len(_AXES), 2)


def build_judge_messages(
    turns: list["Turn"],
    theme: str,
    agent_profiles: dict[str, str] | None = None,
) -> list["Message"]:
    """Build the LLM-as-judge prompt covering the full transcript.

    `agent_profiles` maps agent_id -> a short persona description (e.g.
    "高校生（17歳・Z世代）"). When provided, a roster is included so the judge
    can assess persona_fidelity -- whether each speaker stayed within their
    stated role/knowledge. Without it, persona_fidelity is still requested but
    judged only from the agent_id labels.
    """
    transcript = "\n".join(
        f"turn{t.turn_id} [{t.agent_id}]: {t.original_text}" for t in turns
    )
    roster = ""
    if agent_profiles:
        roster_lines = "\n".join(f"  {aid}: {desc}" for aid, desc in agent_profiles.items())
        roster = f"\n参加者の素性（ペルソナ）:\n{roster_lines}\n"
    system = (
        "あなたはブレインストーミングの品質を評価する中立的な審査員です。"
        "発言者の肩書きや自信ではなく、議論そのものの質を冷静に採点してください。"
    )
    user = (
        f"以下はテーマ「{theme}」についてのブレインストーミングの全記録です。\n"
        f"{roster}"
        "次の4軸をそれぞれ1〜5点で採点し、各軸に一言コメントを付けてください。\n"
        "  naturalness     : 会話としての自然さ。プロンプトの制御文（『新しい視点』『200字以内』等）"
        "の混入、自分語り・自慢、同じ発言の繰り返しがあれば減点。\n"
        "  idea_generation : アイデアがどれだけ出せているか。具体性・多様性・発展の有無。"
        "1つの案に固着していれば減点。"
        "また、参加者が代替案を出さずリスク・コスト・違法性の指摘だけで案を潰す『難癖』に終始している"
        "（例: 法律家が訴訟リスクや個人情報保護の懸念ばかりで、知財活用など建設的な貢献をしない）場合は、"
        "議論を前進させていないものとして減点し、その旨をコメントに明記すること。\n"
        "  theme_relevance : テーマが問うている『具体的な問い・論点』に最後まで留まれているか。"
        "キーワードが表面的に各発言へ登場するだけでは不十分（『LLM』『アイデア』等が出ていても満点にしない）。"
        "特に『〜を改善する方法は？』のようなメタな問いでは、議論が次第に個別アプリの実装相談"
        "（例: テーマが『LLMでブレストを改善する方法』なのに、避難所運営や祭りの混雑対策・発電装置の話に"
        "滑り込んでいく）へ逸脱し、本来の問い＝『手法そのもの』の高度から離れていたら大きく減点する。"
        "序盤と終盤で議論の主題がすり替わっていないか必ず確認すること。\n"
        "  persona_fidelity: 各発言者が自分の立場・職業・知識範囲に沿って喋れているか。"
        "例えば専業主婦や高校生が『ゼロ知識証明』『フェデレーテッド学習』のような専門外の高度な用語を"
        "当然のように使う、全員が同じ専門的口調に収束する、立場相応の素朴な視点が失われている、"
        "といった『ペルソナ崩壊』があれば減点。各人がその人らしく喋れていれば高得点。\n"
        "さらに overall_comment（総評）と improvement_suggestions（具体的な改善提案の配列）を書いてください。\n"
        "必ず次のフォーマットのJSONオブジェクト1つだけを出力してください（前置き・コードフェンス不要）:\n"
        '{"naturalness": 3, "naturalness_comment": "...", '
        '"idea_generation": 4, "idea_generation_comment": "...", '
        '"theme_relevance": 5, "theme_relevance_comment": "...", '
        '"persona_fidelity": 4, "persona_fidelity_comment": "...", '
        '"overall_comment": "...", "improvement_suggestions": ["...", "..."]}\n\n'
        f"全記録:\n{transcript or '(発言なし)'}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_judge_response(raw: str) -> SessionQualityReport:
    """Parse the judge's JSON; return an all-zero report (parse_failed) on failure."""
    if not raw:
        return SessionQualityReport(
            naturalness=0, idea_generation=0, theme_relevance=0,
            overall_comment="(judge returned empty response)",
        )
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
        return SessionQualityReport(
            naturalness=int(data.get("naturalness", 0)),
            naturalness_comment=str(data.get("naturalness_comment", "")),
            idea_generation=int(data.get("idea_generation", 0)),
            idea_generation_comment=str(data.get("idea_generation_comment", "")),
            theme_relevance=int(data.get("theme_relevance", 0)),
            theme_relevance_comment=str(data.get("theme_relevance_comment", "")),
            persona_fidelity=int(data.get("persona_fidelity", 0)),
            persona_fidelity_comment=str(data.get("persona_fidelity_comment", "")),
            overall_comment=str(data.get("overall_comment", "")),
            improvement_suggestions=[str(s) for s in data.get("improvement_suggestions", [])],
        )
    except Exception:
        return SessionQualityReport(
            naturalness=0, idea_generation=0, theme_relevance=0,
            overall_comment=f"(judge response could not be parsed) raw={raw[:200]}",
        )


async def evaluate_session_quality(
    judge_adapter: "LLMAdapter",
    turns: list["Turn"],
    theme: str,
    agent_profiles: dict[str, str] | None = None,
) -> SessionQualityReport:
    """Ask `judge_adapter` to score the session transcript on 4 axes.

    Pass `agent_profiles` (agent_id -> persona description) so the judge can
    assess persona_fidelity meaningfully.
    """
    messages = build_judge_messages(turns, theme, agent_profiles)
    raw = await judge_adapter.complete(messages)
    return parse_judge_response(raw)
