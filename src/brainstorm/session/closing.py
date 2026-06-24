"""Closing sequence for a brainstorm session, per design doc section 6-3.

Triggered when the termination score reaches the TERMINATION_THRESHOLD.
Four steps:

  Step 1  Facilitator's closing declaration (template -- no LLM call needed)
  Step 2a Each agent says which idea from others resonated most (concurrent LLM)
  Step 2b Each agent says what's left to explore / unsaid (concurrent LLM)
  Step 3  Facilitator suggests a follow-up theme via the first agent's LLM

Steps 2a/2b are gathered concurrently per step (independent agents).
Returns closing_turns (a flat list: 2a turns then 2b turns), the Step 1
facilitator declaration string, and the suggested_next_theme string.
"""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from brainstorm.llm import Message
from brainstorm.session.compression import estimate_tokens
from brainstorm.session.models import Turn

if TYPE_CHECKING:
    from brainstorm.session.models import TerminationReason
    from brainstorm.session.orchestrator import SessionAgent

# Step 1 is a template; real brainstorm facilitators don't need LLM for this.
_STEP1_TEMPLATE = (
    "{n}ターンにわたって活発な議論をありがとうございました。"
    "最後に一人ずつ、他の方のアイデアで一番刺さったものを教えてください。"
    "そのあと、まだ言い切れていないことも一言ずつお願いします。"
)


def _build_step2a_messages(
    agent: "SessionAgent",
    theme: str,
    main_turns: list[Turn],
) -> list[Message]:
    """Step 2a: 'which idea from others resonated most + one-line reason'."""
    history = "\n".join(
        f"[{t.agent_id}] {t.original_text}" for t in main_turns[-10:]
    )
    system = (
        f"あなたは「{agent.persona.name}」です。"
        f"ブレインストーミングのテーマは「{theme}」でした。"
        "クロージングの場です。書き言葉ではなく口語で、簡潔に答えてください。"
    )
    user = (
        "これまでの発言の中で、【自分以外の】誰かのアイデアで一番刺さったものを"
        "1つ挙げ、なぜ刺さったか一言で述べてください（自分のアイデアは挙げないでください）。\n\n"
        f"これまでの発言:\n{history or '(記録なし)'}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _build_step2b_messages(
    agent: "SessionAgent",
    theme: str,
    main_turns: list[Turn],
) -> list[Message]:
    """Step 2b: 'what's left to explore / what you didn't get to say'."""
    history = "\n".join(
        f"[{t.agent_id}] {t.original_text}" for t in main_turns[-10:]
    )
    system = (
        f"あなたは「{agent.persona.name}」です。"
        f"ブレインストーミングのテーマは「{theme}」でした。"
        "クロージングの場です。書き言葉ではなく口語で、簡潔に答えてください。"
    )
    user = (
        "このブレインストームで言い切れなかったこと、"
        "次に掘り下げたいと感じていることを一言で教えてください。\n\n"
        f"これまでの発言:\n{history or '(記録なし)'}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _build_next_theme_messages(
    agent: "SessionAgent",
    theme: str,
    closing_turns: list[Turn],
) -> list[Message]:
    """Step 3: ask for a follow-up brainstorm theme suggestion."""
    excerpts = "\n".join(f"- {t.original_text}" for t in closing_turns[:6])
    system = (
        "あなたはブレインストーミングのファシリテーターです。"
        "セッションで出た発言をもとに、次回のブレインストームテーマを提案してください。"
        "テーマは25字以内で、「〜について」「〜を考える」などの形式で提案してください。"
        "テーマだけを出力し、前置きや説明は不要です。"
    )
    user = (
        f"今回のテーマ: {theme}\n\n"
        f"クロージング発言から抜粋:\n{excerpts or '(なし)'}\n\n"
        "次回のブレインストームテーマを1つ提案してください。"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


async def run_closing_sequence(
    agents: dict[str, "SessionAgent"],
    agent_order: list[str],
    main_turns: list[Turn],
    theme: str,
    start_turn_id: int,
) -> tuple[str, list[Turn], str | None]:
    """Run the 3-step closing sequence.

    Returns:
        facilitator_closing  -- Step 1 template string
        closing_turns        -- Step 2a then 2b turns (one per agent per step)
        suggested_next_theme -- Step 3 LLM response (or None on empty session)
    """
    n_turns = start_turn_id - 1
    facilitator_closing = _STEP1_TEMPLATE.format(n=n_turns)

    closing_turns: list[Turn] = []

    # Step 2a -- concurrent across agents
    step2a_texts = await asyncio.gather(
        *(
            agents[aid].adapter.complete(_build_step2a_messages(agents[aid], theme, main_turns))
            for aid in agent_order
        )
    )
    for i, (aid, text) in enumerate(zip(agent_order, step2a_texts)):
        closing_turns.append(
            Turn(
                turn_id=start_turn_id + i,
                agent_id=aid,
                original_text=text,
                token_count_original=estimate_tokens(text),
            )
        )

    step2b_start = start_turn_id + len(agent_order)

    # Step 2b -- concurrent across agents
    step2b_texts = await asyncio.gather(
        *(
            agents[aid].adapter.complete(_build_step2b_messages(agents[aid], theme, main_turns))
            for aid in agent_order
        )
    )
    for i, (aid, text) in enumerate(zip(agent_order, step2b_texts)):
        closing_turns.append(
            Turn(
                turn_id=step2b_start + i,
                agent_id=aid,
                original_text=text,
                token_count_original=estimate_tokens(text),
            )
        )

    # Step 3 -- one LLM call via the first agent's adapter
    suggested_next_theme: str | None = None
    if agent_order:
        first_agent = agents[agent_order[0]]
        suggested_next_theme = await first_agent.adapter.complete(
            _build_next_theme_messages(first_agent, theme, closing_turns)
        )

    return facilitator_closing, closing_turns, suggested_next_theme
