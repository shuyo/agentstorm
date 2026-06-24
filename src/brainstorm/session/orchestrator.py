"""Async brainstorm session orchestrator -- the turn loop, per design doc section 5/7.

Wires personas + an LLM adapter per agent + the facilitator selection logic
(brainstorm.facilitator.select_next_speaker) into a single async run loop that
produces Turn records and a termination reason.

Implemented features
--------------------
  F4   Turn loop, bid gathering (concurrent asyncio.gather), facilitator
       selection, utterance generation.
  F8   History compression pipeline: optional `summarizer_adapter` starts a
       background CompressionService that transitions turns raw→summarizing→
       summarized→compacted; _build_messages uses context_text_for_turn so
       the LLM sees compressed history once it's ready.
  F9   Termination scoring: `enable_termination_scoring=True` (default) runs
       compute_termination_score() after every turn and triggers the 3-step
       closing sequence (closing.py) when the score reaches >= 0.6; a
       0.4..0.6 watch zone waits up to WATCH_MAX_TURNS more turns.

Deferred (still not implemented here -- see feature_list.json)
  F11  Full 4-screen web UI (section 9)

Injected parameters for testing isolation
------------------------------------------
  bid_factory              inject default_bid_factory to avoid JSON parsing
                           in F4 orchestration tests
  enable_termination_scoring=False  keeps turn count deterministic for tests
                           that assert len(result.turns) exactly
  summarizer_adapter=None  disables F8 compression (keeps compression_state
                           always 'raw', matching pre-F8 behaviour)
"""
from __future__ import annotations

import asyncio
import math
import random
from dataclasses import dataclass
from typing import Awaitable, Callable

from brainstorm.facilitator import Bid, FacilitatorDecision, RecentTurn, select_next_speaker
from brainstorm.llm import LLMAdapter, Message
from brainstorm.personas import PersonaDefinition
from brainstorm.session.bidding import BidNormalizer, llm_bid_factory
from brainstorm.session.closing import run_closing_sequence
from brainstorm.session.compression import CompressionService, context_text_for_turn, estimate_tokens
from brainstorm.session.evaluation import (
    build_convergence_result,
    run_convergence_round,
    run_evaluation_round,
)
from brainstorm.session.models import (
    ConvergenceResult,
    ConvergenceRound,
    EvaluationRound,
    SessionResult,
    Turn,
)
from brainstorm.session.phases import DEFAULT_PHASE_BOUNDARIES, SessionPhase, apply_phase_weights, current_phase
from brainstorm.session.termination import (
    TERMINATION_THRESHOLD,
    WATCH_MAX_TURNS,
    WATCH_THRESHOLD,
    compute_termination_score,
)

BidFactory = Callable[["SessionAgent", int, list[Turn], str, random.Random], Awaitable[Bid]]


@dataclass(frozen=True)
class TurnEvent:
    """Emitted to an observer after each turn is produced, so callers (e.g. a CLI)
    can render the session incrementally instead of reimplementing the loop."""

    turn_index: int
    phase: "SessionPhase"
    raw_bids: list[Bid]                 # bids as self-reported (pre phase weighting)
    bids: list[Bid]                     # bids after F13 phase weighting
    decision: FacilitatorDecision
    turn: Turn
    system_chars: int                   # context size of the system message
    user_chars: int                     # context size of the user message

OnTurn = Callable[[TurnEvent], None]
OnEvalRound = Callable[["EvaluationRound"], None]

_STANCES = ("agree", "disagree", "extend", "question", "wildcard")

# F8/§7-3 context assembly: fraction of the model context budget devoted to the
# history block (the rest is left for the system prompt + the model's response).
# Walking a token budget -- instead of a fixed N-turn slice -- is what makes
# summarisation/compaction actually useful: compressed/compacted turns cost less
# so MORE history fits in-budget (audit H-2).
_CONTEXT_BUDGET_FRACTION = 0.6
# Always include at least this many of the most recent turns even if they bust
# the budget, so a tiny model_context_tokens never yields an empty history.
_CONTEXT_MIN_TURNS = 3

# §5-6 user_interrupt: deterministically "digest" a free-text redirect into a
# facilitator directive (no LLM call). The agent never sees the raw text.
_REDIRECT_CHALLENGE_CUES = ("反論", "否定", "違う", "本当に", "疑問", "批判", "おかしい")
_REDIRECT_GOWILD_CUES = ("新しい", "別の", "突飛", "斬新", "全然違う", "ぶっ飛", "奇抜")


def _digest_redirect_directive(text: str) -> str:
    t = text or ""
    if any(c in t for c in _REDIRECT_CHALLENGE_CUES):
        return "challenge"
    if any(c in t for c in _REDIRECT_GOWILD_CUES):
        return "go_wild"
    return "pivot_now"

_STANCE_GUIDANCE = {
    # ① agree/extend: 「直前の発言」固定から「セッション全体の有望アイデア」参照へ変更
    "agree": (
        "これまでの発言の中で最も発展可能性があると思うアイデアを1つ選び（直前でなくてよい）、"
        "それを自分の生活・職業文脈に当てはめて一歩具体的に前進させてください。"
    ),
    # ② disagree: 「別の視点を提示」から「失敗シナリオを正面から論じる」に強化
    "disagree": (
        "直前のアイデアが失敗するシナリオを具体的に1つ挙げてください。"
        "コスト・法規制・実現性・ユーザー行動のいずれかの軸で、"
        "なぜこのアイデアが機能しないかを正面から論じてください。"
        "新しいアイデアを出す必要はありません——批判・指摘に集中してください。"
    ),
    # ① extend: 「直前」固定を外し、セッション全体から選ばせる
    "extend": (
        "これまでの発言の中で最も面白いと思うアイデアを1つ選び（直前でなくてよい）、"
        "新しい切り口・具体策・応用先を付け加えて発展させてください。"
    ),
    "question": (
        "これまでの発言の中で前提が怪しいと感じる主張や、"
        "掘り下げると面白そうな点を1つ選んで鋭く質問してください。"
        "相手の考えを引き出し、議論の盲点をあぶり出すことが目的です。"
    ),
    # ③ wildcard: テーマに係留した「意外な角度」へ。無関係な技術の持ち込みを禁止
    "wildcard": (
        "テーマに対して、これまで誰も触れていない意外な角度・前提の転換・斜めからの切り口を1つ持ち込んでください。"
        "ただし必ずテーマに直接資する内容にすること——テーマと無関係な業界・技術（例: 流行りのバズワード）を"
        "唐突に持ち出して脱線させるのは禁止です。"
        "あくまで『今のテーマをこう捉え直すと面白い』という発想の飛躍を狙ってください。"
    ),
}


@dataclass(frozen=True)
class SessionAgent:
    agent_id: str
    persona: PersonaDefinition
    adapter: LLMAdapter


async def default_bid_factory(
    agent: "SessionAgent", turn_index: int, turns: list[Turn], theme: str, rng: random.Random
) -> Bid:
    """Deterministic seeded bid -- no LLM call.  Kept for F4 orchestration tests."""
    return Bid(
        agent_id=agent.agent_id,
        summary=f"turn{turn_index}での所感",
        want_to_speak=round(rng.random(), 2),
        want_to_pivot=round(rng.random(), 2),
        stance=rng.choice(_STANCES),
    )


class BrainstormSession:
    """Runs an async multi-persona brainstorm turn loop to completion."""

    def __init__(
        self,
        agents: list[SessionAgent],
        turn_limit: int,
        theme: str,
        rng: random.Random | None = None,
        bid_factory: BidFactory | None = None,
        # F9: set False to keep turn count deterministic in orchestration tests
        enable_termination_scoring: bool = True,
        # F8: provide a summarizer LLMAdapter to enable history compression
        summarizer_adapter: LLMAdapter | None = None,
        model_context_tokens: int = 8000,
        # F13: phase boundaries as fractions of turn_limit
        phase_boundaries: tuple[float, float] = DEFAULT_PHASE_BOUNDARIES,
        # F15: run evaluation every N turns (0 = disabled)
        eval_interval: int = 0,
        # F17: progressive convergence target (0 = independent F15 rounds; >0 =
        # tournament-style narrowing toward this many surviving ideas). Uses
        # eval_interval for cadence. Result is attached to SessionResult.convergence.
        convergence_target: int = 0,
        # §4-3: normalise each agent's bid scores against its own moving average
        # before the facilitator sees them, to cancel per-model scale bias.
        normalize_bids: bool = True,
        # §5-6 user_interrupt: a queue the run loop drains at each turn boundary.
        # Messages: {"interrupt_type": stop|redirect|nudge|inject_persona|slow_down,
        #            "text"?: str, "target_agent"?: str, "agent"?: SessionAgent}.
        interrupt_queue: "asyncio.Queue | None" = None,
        # Observability: invoked per turn / per eval round for incremental rendering
        on_turn: "OnTurn | None" = None,
        on_eval_round: "OnEvalRound | None" = None,
        on_convergence_round: "Callable[[ConvergenceRound], None] | None" = None,
        # Lightweight progress text for the UI between turns (e.g. "deciding next
        # speaker", "{name} is thinking"). Lets the Live screen show a spinner so
        # the user knows what they are waiting on during slow real-LLM calls.
        on_status: "Callable[[str], None] | None" = None,
    ) -> None:
        if not agents:
            raise ValueError("agents must not be empty")
        if turn_limit < 1:
            raise ValueError("turn_limit must be >= 1")
        if not theme.strip():
            raise ValueError("theme must not be empty -- a brainstorm needs a topic")

        self._agents: dict[str, SessionAgent] = {a.agent_id: a for a in agents}
        if len(self._agents) != len(agents):
            raise ValueError("agent_id values must be unique")
        self._agent_order = [a.agent_id for a in agents]
        self._turn_limit = turn_limit
        self._theme = theme
        self._rng = rng if rng is not None else random.Random()
        self._bid_factory = bid_factory or llm_bid_factory
        self._enable_termination_scoring = enable_termination_scoring
        self._summarizer_adapter = summarizer_adapter
        self._model_context_tokens = model_context_tokens
        self._phase_boundaries = phase_boundaries
        self._eval_interval = eval_interval
        self._convergence_target = convergence_target
        self._normalize_bids = normalize_bids
        self._interrupt_queue = interrupt_queue
        self._on_turn = on_turn
        self._on_eval_round = on_eval_round
        self._on_convergence_round = on_convergence_round
        self._on_status = on_status

    def _emit_status(self, text: str) -> None:
        if self._on_status is not None:
            self._on_status(text)

    async def run(self) -> SessionResult:
        # `turns` is the CANONICAL record: every turn with its original_text,
        # never compacted -- it is what SessionResult returns and what extraction,
        # voting, counts and the UI consume (design 7-1: original_text is always
        # retained). The compression service gets a SEPARATE working list
        # (`ctx_turns`) it may compact destructively for token accounting; that
        # never touches the canonical record. Summarisation mutates the shared
        # Turn objects' compressed_text, so context assembly still benefits.
        turns: list[Turn] = []
        ctx_turns: list[Turn] = []
        recent_turns: list[RecentTurn] = []

        # F8: start background compression service if a summarizer was provided
        compression_svc: CompressionService | None = None
        if self._summarizer_adapter is not None:
            compression_svc = CompressionService(
                self._summarizer_adapter, ctx_turns, self._model_context_tokens
            )
            await compression_svc.start()

        # F9: watch-zone state
        watch_count = 0
        score_triggered = False
        termination_reason = "turn_limit"

        # F13: phase tracking
        phases: list[SessionPhase] = []

        # §4-3: per-agent moving-average bid normaliser (fresh per run)
        bid_normalizer = BidNormalizer() if self._normalize_bids else None

        # F15: evaluation state
        evaluation_rounds: list[EvaluationRound] = []
        featured_turn_ids: list[int] = []
        discarded_turn_ids: list[int] = []
        # M-5/L-10: track featured-idea growth to feed termination scoring
        prev_featured_count = 0
        last_idea_turn: int | None = None

        # F17: progressive convergence state
        convergence_rounds: list[ConvergenceRound] = []
        convergence_pool: list[int] = []  # surviving candidate turn_ids

        # §5-6 user_interrupt state
        slow_down = False

        try:
            for turn_index in range(1, self._turn_limit + 1):
                # §5-6: drain user interrupts at the turn boundary. The facilitator
                # digests them into the next directive/nudge/speaker; agents never
                # see the raw text.
                pending_directive: str | None = None
                pending_nudge: str | None = None
                pending_force_speaker: str | None = None
                if self._interrupt_queue is not None:
                    while not self._interrupt_queue.empty():
                        msg = self._interrupt_queue.get_nowait()
                        itype = msg.get("interrupt_type")
                        if itype == "stop":
                            termination_reason = "user_stop"
                            score_triggered = True
                        elif itype == "redirect":
                            pending_directive = _digest_redirect_directive(msg.get("text", ""))
                            pending_nudge = (msg.get("text") or "")[:30] or None
                        elif itype == "nudge":
                            pending_nudge = (msg.get("text") or "")[:30] or None
                            if msg.get("target_agent"):
                                pending_force_speaker = msg["target_agent"]
                        elif itype == "inject_persona":
                            agent = msg.get("agent")
                            if agent is not None and agent.agent_id not in self._agents:
                                self._agents[agent.agent_id] = agent
                                self._agent_order.append(agent.agent_id)
                        elif itype == "slow_down":
                            slow_down = True
                    if termination_reason == "user_stop":
                        break  # stop -> closing sequence (score_triggered)

                # F13: determine current phase and apply stance weights to bids
                phase = current_phase(turn_index, self._turn_limit, self._phase_boundaries)

                # Gather all agents' bids concurrently
                self._emit_status("次の発言者を決めています…")
                raw_bids = list(await asyncio.gather(
                    *(
                        self._bid_factory(
                            self._agents[aid], turn_index, turns, self._theme, self._rng
                        )
                        for aid in self._agent_order
                    )
                ))
                # §4-3: normalise per-agent bid scale, THEN F13 phase weights
                norm_bids = bid_normalizer.normalize(raw_bids) if bid_normalizer else raw_bids
                bids = apply_phase_weights(norm_bids, phase)
                # §5-6 slow_down: dampen eagerness (soft -- a turn-based loop always
                # has one speaker; this lowers intensity rather than truly pausing).
                if slow_down:
                    bids = [b.model_copy(update={"want_to_speak": b.want_to_speak * 0.5}) for b in bids]

                decision = select_next_speaker(bids, recent_turns, self._rng)
                # §5-6: apply digested interrupt overrides for this turn.
                if pending_force_speaker and pending_force_speaker in self._agents:
                    decision = decision.model_copy(update={"next_speaker": pending_force_speaker})
                if pending_directive:
                    decision = decision.model_copy(update={"directive": pending_directive})
                if pending_nudge:
                    decision = decision.model_copy(update={"nudge": pending_nudge})
                speaker = self._agents[decision.next_speaker]
                chosen_bid = next(b for b in bids if b.agent_id == decision.next_speaker)

                # When compression is active, build context from ctx_turns (the
                # compaction working set) so summarised/compacted turns shrink the
                # window; otherwise use the canonical turns directly.
                context_turns = ctx_turns if compression_svc is not None else turns
                messages = self._build_messages(speaker, decision, chosen_bid, turns,
                                                featured_turn_ids, discarded_turn_ids, phase,
                                                context_turns=context_turns)
                self._emit_status(f"{speaker.persona.name} が発言を考えています…")
                text = await speaker.adapter.complete(messages)

                turn = Turn(
                    turn_id=turn_index,
                    agent_id=speaker.agent_id,
                    original_text=text,
                    token_count_original=estimate_tokens(text),
                )
                turns.append(turn)
                if compression_svc is not None:
                    ctx_turns.append(turn)  # mirror into the compaction working set
                phases.append(phase)
                recent_turns.append(
                    RecentTurn(
                        agent_id=speaker.agent_id,
                        stance=chosen_bid.stance,
                        bid_summary=chosen_bid.summary,
                    )
                )

                # Observability: let callers render this turn as it happens.
                if self._on_turn is not None:
                    sys_chars = sum(len(m["content"]) for m in messages if m["role"] == "system")
                    usr_chars = sum(len(m["content"]) for m in messages if m["role"] == "user")
                    self._on_turn(
                        TurnEvent(
                            turn_index=turn_index,
                            phase=phase,
                            raw_bids=raw_bids,
                            bids=bids,
                            decision=decision,
                            turn=turn,
                            system_chars=sys_chars,
                            user_chars=usr_chars,
                        )
                    )

                # Evaluation cadence: every eval_interval turns (>= 2 turns exist)
                if self._eval_interval > 0 and turn_index % self._eval_interval == 0 and len(turns) >= 2:
                    if self._convergence_target > 0:
                        # F17: progressive convergence -- narrow a shrinking pool.
                        # Add any new turns since the last round to the pool, then
                        # keep ~60% (never below the target) so it converges.
                        for t in turns:
                            if t.turn_id not in convergence_pool and t.turn_id not in discarded_turn_ids:
                                convergence_pool.append(t.turn_id)
                        keep = max(self._convergence_target, math.ceil(len(convergence_pool) * 0.6))
                        cround = await run_convergence_round(
                            self._agents, self._agent_order, turns, self._theme,
                            candidate_ids=sorted(convergence_pool),
                            round_index=len(convergence_rounds) + 1,
                            at_turn=turn_index,
                            keep=keep,
                        )
                        convergence_rounds.append(cround)
                        convergence_pool = list(cround.survivors)
                        for tid in cround.eliminated:
                            if tid not in discarded_turn_ids:
                                discarded_turn_ids.append(tid)
                        featured_turn_ids = list(convergence_pool)  # survivors stay featured
                        if self._on_convergence_round is not None:
                            self._on_convergence_round(cround)
                    else:
                        # F15: independent peer-evaluation round
                        ev_round = await run_evaluation_round(
                            self._agents, self._agent_order, turns, self._theme, turn_index
                        )
                        evaluation_rounds.append(ev_round)
                        for tid in ev_round.featured_turn_ids:
                            if tid not in featured_turn_ids:
                                featured_turn_ids.append(tid)
                        for tid in ev_round.discarded_turn_ids:
                            if tid not in discarded_turn_ids:
                                discarded_turn_ids.append(tid)
                        if self._on_eval_round is not None:
                            self._on_eval_round(ev_round)

                # F8: enqueue the turn that just became "not the most recent"
                # (the one before the turn we just appended) for summarisation.
                if compression_svc is not None and len(turns) >= 2:
                    compression_svc.enqueue(turns[-2])

                # F9: termination scoring
                if self._enable_termination_scoring:
                    # M-5/L-10: derive idea-exhaustion / goal-achieved signals from
                    # the F15/F17 voting state when an eval cadence is active;
                    # otherwise leave None so termination uses its text/stance
                    # fallback heuristics.
                    turns_since_new_idea = None
                    featured_stances = None
                    if self._eval_interval > 0:
                        if len(featured_turn_ids) > prev_featured_count:
                            prev_featured_count = len(featured_turn_ids)
                            last_idea_turn = turn_index
                        if last_idea_turn is not None:
                            turns_since_new_idea = turn_index - last_idea_turn
                        stance_by_turn = {i + 1: rt.stance for i, rt in enumerate(recent_turns)}
                        featured_stances = [
                            stance_by_turn[t] for t in featured_turn_ids if t in stance_by_turn
                        ]
                    score = compute_termination_score(
                        turns, recent_turns, self._turn_limit, turn_index,
                        turns_since_new_idea=turns_since_new_idea,
                        featured_stances=featured_stances,
                    )
                    if score.total >= TERMINATION_THRESHOLD:
                        termination_reason = score.dominant_reason
                        score_triggered = True
                        break
                    elif score.total >= WATCH_THRESHOLD:
                        watch_count += 1
                        if watch_count >= WATCH_MAX_TURNS:
                            termination_reason = score.dominant_reason
                            score_triggered = True
                            break
                    else:
                        watch_count = 0  # score retreated; reset watch counter

        finally:
            if compression_svc is not None:
                await compression_svc.stop()

        # F9: run closing sequence when termination was score-driven
        facilitator_closing: str | None = None
        closing_turns: list[Turn] = []
        suggested_next_theme: str | None = None

        if score_triggered:
            # Use the real last turn number (turns[-1].turn_id), NOT len(turns):
            # F8 compaction shrinks the `turns` list in place (5 turns -> 1
            # compacted entry), so len(turns) drastically under-counts. turn_ids
            # stay sequential, so the last turn's id is the true turn count.
            last_turn_id = turns[-1].turn_id if turns else 0
            facilitator_closing, closing_turns, suggested_next_theme = (
                await run_closing_sequence(
                    self._agents,
                    self._agent_order,
                    turns,
                    self._theme,
                    start_turn_id=last_turn_id + 1,
                )
            )

        # F17: assemble the convergence record (None unless convergence ran)
        convergence: ConvergenceResult | None = None
        if convergence_rounds:
            convergence = build_convergence_result(
                self._theme, turns, convergence_rounds, self._convergence_target
            )

        return SessionResult(
            turns=turns,
            termination_reason=termination_reason,
            closing_turns=closing_turns,
            facilitator_closing=facilitator_closing,
            suggested_next_theme=suggested_next_theme,
            phases=phases,
            evaluation_rounds=evaluation_rounds,
            featured_turn_ids=featured_turn_ids,
            discarded_turn_ids=discarded_turn_ids,
            convergence=convergence,
        )

    def _build_messages(
        self,
        speaker: SessionAgent,
        decision,
        bid: Bid,
        turns: list[Turn],
        featured_turn_ids: list[int] | None = None,
        discarded_turn_ids: list[int] | None = None,
        phase: SessionPhase | None = None,
        context_turns: list[Turn] | None = None,
    ) -> list[Message]:
        featured_turn_ids = featured_turn_ids or []
        discarded_turn_ids = discarded_turn_ids or []
        # `turns` is the canonical record (used for self-reference detection and
        # the featured block). `context_turns` is the compression-managed list
        # (with compacted entries) used to build the history window; falls back
        # to the canonical record when compression is disabled.
        if context_turns is None:
            context_turns = turns

        # F14: critic personas get an amplified system prompt
        critic_note = (
            "\n批評モードで参加しています。他の参加者の提案のうち最も問題のあるものを選び、"
            "具体的な数値・事例・リスクを挙げて論破してください。"
            "建設的に聞こえる必要はありません——正直で厳しい批評が求められています。"
            if getattr(speaker.persona, "critic_mode", False) else ""
        )
        # Constructive-expertise nudge for NON-critic personas. Domain experts
        # (e.g. a lawyer) otherwise drift into pure veto-mode -- nitpicking
        # litigation/PII risk without advancing ideation. Critic-mode personas
        # are exempt: pure critique IS their role.
        constructive_note = (
            ""
            if getattr(speaker.persona, "critic_mode", False)
            else (
                "\nあなたの専門知識は、アイデアを潰すため（リスク・コスト・違法性の指摘だけ）ではなく、"
                "アイデアを前進させるために使ってください。"
                "懸念を述べるなら、その専門分野からの建設的な代替案・活用策を必ず1つ添えること"
                "（例: 法律家なら訴訟リスクの難癖に終始せず、知財・特許・ライセンス・契約をアイデアを実現する"
                "道具として提案する。技術者なら『実装が無理』で止めず実装の工夫を出す）。"
            )
        )
        # Extract keywords the speaker has already used in their own past turns
        own_past_turns = [t for t in turns if t.agent_id == speaker.agent_id]
        own_keyword_note = ""
        if len(own_past_turns) >= 2:
            # List the last 2 own utterances so the LLM can see what it already said
            own_excerpts = "、".join(
                f"「{t.original_text[:30]}…」" for t in own_past_turns[-2:]
            )
            own_keyword_note = (
                f"\n【重要】あなた自身（{speaker.agent_id}）はすでに次のような発言をしています: {own_excerpts}。"
                "同じキーワード・観点・例を繰り返さず、今回は別の角度から貢献してください。"
            )

        # §2-2 presence attributes: surface ONE flavor detail per turn (rotating
        # by how many times this persona has spoken), plus the persona's thinking
        # bias and its never-say constraint -- otherwise this whole attribute
        # group is dead data and personas read flat (audit L-1).
        pres = speaker.persona.presence
        _presence_fields = [
            ("趣味", pres.hobby),
            ("出身地から来る価値観", pres.hometown_trace),
            ("座右の銘", pres.motto),
            ("影響を受けたもの", pres.influence),
            ("よく使うたとえ話のジャンル", pres.analogy_genre),
            ("自分と全然違うタイプの身近な人", pres.contrasting_person),
        ]
        _plabel, _pval = _presence_fields[len(own_past_turns) % len(_presence_fields)]
        presence_note = (
            f"\n【人物の彩り】あなたの背景の一つ: {_plabel}＝{_pval}。"
            "関連しそうなときに限り、この種の背景を1つだけ自然に滲ませてよい（毎回は語らない）。"
            f"\nあなたが陥りがちな思考の癖: {speaker.persona.speech.biases}。"
            f"\nあなたが絶対に言わない・言いそうにないこと: {speaker.persona.speech.never_says}。これは言わないこと。"
        )

        system = (
            f"あなたは「{speaker.persona.name}」というペルソナです（agent_id={speaker.agent_id}）。"
            f"属性: {speaker.persona.summary}。価値観タグ: {', '.join(speaker.persona.value_tags)}。"
            f"話し方の特徴: {speaker.persona.speech.tone}。"
            f"これはブレインストーミングの場で、テーマは「{self._theme}」です。"
            "実際の会話のように、書き言葉ではなく口語で、簡潔にテンポよく発言してください。"
            # ★ Conversational interplay: without an explicit reaction the model
            # produces independent, summary-like statements and the brainstorm
            # loses its back-and-forth ("それ面白い"/"ちょっと違う") feel.
            "\nこれは議事録ではなく生きた雑談・議論です。直前の相手の発言に対して、"
            "まず自然な一言リアクション（例:『それ面白いですね』『なるほど』『うーん、ちょっと違う気がする』"
            "『たしかに、でも』など、賛否や驚き・共感）を返してから、自分の考えを続けてください。"
            "相手に話しかけるように、相手の言葉を一部拾って応じること。"
            # Verbal-tic suppression: speech.tone bakes in catchphrases that the
            # model otherwise repeats every turn, reading mechanically. Vary them
            # rather than banning them outright (banning flattened the speech).
            "\n口語の砕けた言い回しや感情表現は歓迎しますが、"
            "同じ口癖・前置き（「なんというか」「要するに」など）を毎回同じように繰り返さないこと。"
            "リアクションや言い回しは毎回少しずつ変えて、同じ言葉で発言を始めないでください。"
            # Self-reference prevention: own past turns are labelled with own agent_id
            f"\n会話履歴の [{speaker.agent_id}] という発言はすべてあなた自身の過去の発言です。"
            "自分の過去発言を他人の発言として引用・評価しないでください。"
            # Anti-self-promotion: brainstorming is about generating ideas, not advertising
            "\nここはブレインストーミングの場です。自分の製品・会社・実績・経歴を宣伝する場ではありません。"
            "「私の/俺の〇〇では〜」「私が〜を実装した」など自慢・自分語りは禁止です。"
            "あなたの専門的視点をアイデアの根拠として使うのはOKですが、主役はアイデアであり、あなた自身ではありません。"
            # ★ Persona fidelity / knowledge boundaries (design doc 2-2 behavior rules).
            # Without this, every persona drifts to the same technical jargon and the
            # distinct lay/domain-naive viewpoints -- the whole point of personas --
            # collapse. NOTE: do NOT name specific jargon here ("ゼロ知識証明" etc.) --
            # naming a term as forbidden primes the model to actually use it (this is
            # exactly why federated-learning/CO2 tangents kept appearing).
            "\n必ずあなた自身の職業・生活の実感に根ざして発言してください。"
            "あなたの職業・生活ではまず使わない高度な専門用語や流行りの技術用語を、"
            "テーマと関係なく持ち出さないこと。"
            "専門外の話題では専門家のフリをせず、知らないことは知らないと認め、"
            "自分の生活実感からの素朴な疑問や具体的な不安として反応してください。"
            "「一般的に」「普通は」と一般論で語らず、「私の場合は」「うちでは」と自分の文脈で具体的に話すこと。"
            # §2-2 / §5-5 generation constraints.
            "\n「〜と思います」で発言を締めないでください。言い切るか、疑問形で終えること。"
            "他人の意見の要約や「整理すると」「まとめると」で発言を始めないでください（議論を収束させない）。"
            # ★ Output format rule: keep instruction text OUT of the response.
            # The model was echoing prompt phrases like "新しい視点（200字以内）" as
            # literal headers. Tell it to emit only the spoken line itself.
            "\n出力は実際に話す発言の本文だけにしてください。"
            "「新しい視点」「200字以内」「質問:」のような見出し・ラベル・字数表記・箇条書き記号などの"
            "メタテキストは一切書かず、200字以内の自然な話し言葉だけを出力してください。"
            + constructive_note
            + own_keyword_note
            + critic_note
            + presence_note
        )

        # F8/§7-3,7-6: assemble the history window from the compression-managed
        # list (which may hold compacted multi-turn entries), using compressed
        # text where available, and walk newest->oldest under a token budget
        # rather than a fixed 5-turn slice -- so compression actually lets more
        # history fit in-budget instead of being dead weight (audit H-2).
        # F15: discarded turns are excluded from the window.
        candidates = [t for t in context_turns if t.turn_id not in discarded_turn_ids]
        budget = self._model_context_tokens * _CONTEXT_BUDGET_FRACTION
        chosen: list[tuple[Turn, str]] = []
        used = 0
        for i in range(len(candidates) - 1, -1, -1):
            t = candidates[i]
            is_most_recent = (i == len(candidates) - 1)
            text = context_text_for_turn(t, is_most_recent)
            cost = estimate_tokens(text)
            # Always keep the most recent _CONTEXT_MIN_TURNS even if over budget.
            if len(chosen) >= _CONTEXT_MIN_TURNS and used + cost > budget:
                break
            chosen.append((t, text))
            used += cost
        chosen.reverse()
        history = "\n".join(f"[{t.agent_id}] {text}" for t, text in chosen)

        # F15: inject featured ideas as a highlighted block
        featured_block = ""
        if featured_turn_ids:
            featured_turns = [t for t in turns if t.turn_id in featured_turn_ids]
            if featured_turns:
                lines = [f"  turn{t.turn_id}[{t.agent_id}]: {t.original_text}" for t in featured_turns]
                featured_block = (
                    "\n【高評価アイデア（参加者投票で選ばれた注目発言）】\n"
                    + "\n".join(lines)
                    + "\n"
                )

        directive_note = f"directive={decision.directive}"
        if decision.nudge:
            directive_note += f" / nudge: {decision.nudge}"

        # §5-5: directive-conditioned behavioral constraints. challenge/go_wild
        # change what the agent must DO, beyond the bare stance guidance (audit
        # M-1). These take effect whenever the facilitator (or a future
        # user_interrupt redirect, §5-6) issues the directive.
        directive_guidance = ""
        if decision.directive == "challenge" and history:
            directive_guidance = (
                "\n【指示】今回は直前の発言者の意見に正面から異議を唱えてください。"
                "必ずその発言に具体的に言及し、どこに・なぜ反対なのかを自分の生活・職業の文脈で示すこと。"
            )
        elif decision.directive == "go_wild":
            directive_guidance = (
                "\n【指示】今回は誰も言っていない突飛な切り口から始めてください。"
                "これまでの話の延長や整理ではなく、全く新しい角度の発想を出すこと。"
            )

        # When there is no history yet, stance-based guidance that references
        # "previous ideas" or implies critique of existing remarks makes no sense
        # and produces the "それ、コスト何円？" artifact (referencing nothing).
        # Override to a neutral opening instruction in that case.
        if not history:
            stance_guidance = (
                "ブレインストーミングの最初の発言として、"
                f"テーマ「{self._theme}」について、あなた自身の立場・専門・経験から見た"
                "具体的なアイデア・可能性・わくわくする切り口を1つ提示してください。"
                "まだ他の発言はないので、批判・同意・拡張ではなく、議論の起点となる発言をしてください。"
                "いきなりリスク・プライバシー・コスト・法規制などの懸念から入らないこと"
                "（懸念出しは議論が出そろってからの役割です）。"
            )
        else:
            stance_guidance = _STANCE_GUIDANCE[bid.stance]

        # F13 follow-up: in the synthesize phase, agents kept spawning brand-new
        # mechanisms instead of converging (judge feedback). Add a consolidation
        # directive so this phase actually synthesizes.
        phase_hint = (
            "（ここは統合フェーズです。新しい仕組みを増やすのではなく、"
            "これまで出たアイデアの中から有望な2〜3個を選んで組み合わせる・絞り込む・"
            "優先順位をつける形で、議論を収束させてください。）"
            if phase == "synthesize" and history else ""
        )
        # In the divergence phase the goal is to widen the idea space; jumping
        # straight to privacy/security/cost/legal objections kills it. Defer those
        # to the critique phase (critic personas are exempt -- critique is their job).
        if phase == "diverge" and history and not getattr(speaker.persona, "critic_mode", False):
            phase_hint += (
                "（今は発散フェーズ。アイデアを広げることが最優先です。"
                "リスク・プライバシー・コスト・法規制などの懸念から入らず、"
                "可能性や面白い切り口を足してください。）"
            )

        # Cross-agent echo suppression: flag if the last turn was by someone else
        # and we're about to repeat the same conclusion/criticism. Phrased as a
        # constraint, NOT as a quotable instruction the model might echo.
        last_turn = turns[-1] if turns else None
        echo_warning = (
            f"（直前の [{last_turn.agent_id}] と同じ結論・同じ数値の繰り返しは避けること）"
            if last_turn and last_turn.agent_id != speaker.agent_id else ""
        )

        # Anti-drift re-anchor: `extend` keeps drilling into the latest concrete
        # example, so a meta theme ("how to improve X") snowballs into an
        # object-level app discussion and loses altitude. Re-anchor every turn
        # (once history exists) to the theme's actual question. Parenthetical
        # constraint, not a quotable header (avoids the meta-text-leak problem).
        theme_anchor = (
            f"（このブレストの主題は「{self._theme}」です。直前の具体例の細部を"
            "ふくらませるだけの発言は避け、主題そのものへの新しい答え・観点になっているか確認すること。"
            "話が個別の応用先に逸れていると感じたら、主題の問いに引き戻してください。）"
            if history else ""
        )

        user = (
            f"{directive_note}\n直近の発言:\n{history or '(まだ発言はありません)'}\n"
            + featured_block
            + f"あなたの番です。{stance_guidance}"
            + directive_guidance
            + phase_hint
            + theme_anchor
            + echo_warning
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
