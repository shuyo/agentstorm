"""Manual CLI smoke test that runs a brainstorm session against a *live*
OpenAI-compatible endpoint (OpenAI / vLLM / any OpenAI-compatible gateway).

This is NOT part of the automated test suite (CLAUDE.md forbids live LLM calls
in tests) -- it's a developer-facing tool to manually verify that personas,
the facilitator, the session loop, and OpenAICompatAdapter all work together
against a real model, end to end, from the command line.

Configuration is read from the environment, matching the OpenAI-compatible
adapter conventions already in brainstorm.llm:
  OPENAI_API_BASE  -- base URL of the chat-completions endpoint
                      (default: https://api.openai.com/v1)
  OPENAI_API_KEY   -- bearer token (optional -- e.g. local vLLM needs none)
  OPENAI_MODEL     -- model name to request (required)
  OPENAI_TIMEOUT   -- per-request HTTP timeout in seconds (default: 300 --
                      generous because brainstorm-length completions against
                      local/slow endpoints routinely exceed httpx's 5s default
                      and raise httpx.ReadTimeout)

Usage examples:
  export OPENAI_API_BASE=https://api.openai.com/v1
  export OPENAI_API_KEY=sk-...
  export OPENAI_MODEL=gpt-4o-mini
  ./.venv/Scripts/python.exe scripts/run_live_brainstorm.py \\
      --theme "週末の過ごし方を変える新サービス" --personas P-01 P-05 P-09 --turns 6

  # list available persona ids/names
  ./.venv/Scripts/python.exe scripts/run_live_brainstorm.py --list-personas
"""
from __future__ import annotations

import argparse
import asyncio
import os
import random
import sys

from brainstorm.extraction import extract_ideas_llm
from brainstorm.llm import LLMConfig, build_adapter
from brainstorm.personas import DynamicPersonaError, generate_dynamic_persona, load_presets
from brainstorm.session import BrainstormSession, SessionAgent, TurnEvent
from brainstorm.session.phases import DEFAULT_PHASE_BOUNDARIES
from brainstorm.session.quality import evaluate_session_quality

# The adapter looks up the API key via this env var name (see api_key_env).
_API_KEY_ENV = "OPENAI_API_KEY"


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--theme", help="brainstorm theme/topic to discuss")
    parser.add_argument(
        "--provider",
        choices=("openai", "anthropic"),
        default="openai",
        help="LLM provider (default: openai-compatible via OPENAI_* env; 'anthropic' uses ANTHROPIC_* env)",
    )
    parser.add_argument(
        "--personas",
        nargs="+",
        metavar="PERSONA_ID",
        help="persona preset ids to seat at the table, e.g. P-01 P-05 P-09 (default: first 4 presets)",
    )
    parser.add_argument("--turns", type=int, default=6, help="number of turns to run (default: 6)")
    parser.add_argument("--seed", type=int, default=None, help="seed the facilitator/bid RNG for reproducibility")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="also print each agent's bid and the facilitator's next-speaker decision/reason before each turn",
    )
    parser.add_argument(
        "--phase-boundaries",
        nargs=2,
        type=float,
        metavar=("DIVERGE_END", "CRITIQUE_END"),
        default=list(DEFAULT_PHASE_BOUNDARIES),
        help="phase boundaries as fractions of --turns (default: 0.4 0.7)",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=0,
        metavar="N",
        help="run peer-evaluation round every N turns (0 = disabled, default: 0)",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="after the session, have a judge LLM score it on naturalness / idea-generation / theme-relevance",
    )
    parser.add_argument(
        "--add-dynamic-persona",
        action="store_true",
        help="F7: before the session, have an LLM generate a 5th persona that fills gaps left by the selected presets",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="F10: after the session, run LLM-based idea/seed/insight extraction (section 8) and print the result",
    )
    parser.add_argument(
        "--compress",
        action="store_true",
        help="F8: enable async history compression (adds a summariser LLM call per turn; only compacts once context is large)",
    )
    parser.add_argument(
        "--converge",
        type=int,
        default=0,
        metavar="N",
        help="F17: progressive convergence -- narrow ideas toward N survivors across eval rounds (0 = off; requires --eval-interval)",
    )
    parser.add_argument(
        "--list-personas", action="store_true", help="print all available persona ids and names, then exit"
    )
    return parser.parse_args(argv)


def _list_personas() -> None:
    for preset in load_presets():
        print(f"{preset.id}\t{preset.name}\t{preset.summary}")


def _build_llm_config(provider: str = "openai") -> LLMConfig:
    if provider == "anthropic":
        model = os.environ.get("ANTHROPIC_MODEL")
        if not model:
            raise SystemExit("ANTHROPIC_MODEL is not set -- export it before running with --provider anthropic")
        return LLMConfig(
            provider="anthropic",
            model=model,
            base_url=os.environ.get("ANTHROPIC_BASE_URL"),
            api_key_env="ANTHROPIC_API_KEY",
            timeout=float(os.environ.get("ANTHROPIC_TIMEOUT", "300")),
        )
    model = os.environ.get("OPENAI_MODEL")
    if not model:
        raise SystemExit("OPENAI_MODEL is not set -- export it before running this script")
    return LLMConfig(
        provider="openai",
        model=model,
        base_url=os.environ.get("OPENAI_API_BASE"),
        api_key_env=_API_KEY_ENV,
        timeout=float(os.environ.get("OPENAI_TIMEOUT", "300")),
    )


def _select_personas(persona_ids: list[str] | None):
    presets = {preset.id: preset for preset in load_presets()}
    if not persona_ids:
        return list(presets.values())[:4]

    selected = []
    for persona_id in persona_ids:
        try:
            selected.append(presets[persona_id])
        except KeyError:
            available = ", ".join(sorted(presets))
            raise SystemExit(f"Unknown persona id {persona_id!r}. Available: {available}")
    return selected


async def _run(args: argparse.Namespace) -> None:
    if not args.theme:
        raise SystemExit("--theme is required (use --list-personas to browse persona ids first)")

    # L-19: validate phase boundaries (0 < diverge_end < critique_end < 1).
    b0, b1 = args.phase_boundaries
    if not (0 < b0 < b1 < 1):
        raise SystemExit(
            f"--phase-boundaries must satisfy 0 < DIVERGE_END < CRITIQUE_END < 1 (got {b0} {b1})"
        )
    # L-18: --converge does nothing without an eval cadence.
    if args.converge and not args.eval_interval:
        raise SystemExit("--converge requires --eval-interval > 0 (convergence rounds run on the eval cadence)")

    llm_config = _build_llm_config(args.provider)
    personas = _select_personas(args.personas)

    # F7: optionally generate a 5th persona that fills gaps left by the 4 presets.
    if args.add_dynamic_persona:
        gen_adapter = build_adapter(llm_config)
        try:
            result = await generate_dynamic_persona(gen_adapter, personas, args.theme)
            personas = personas + [result.persona]
            print("=== Dynamic persona generated (F7) ===")
            print(f"    missing_axes: {result.reasoning.missing_axes}")
            print(f"    why: {result.reasoning.why_this_persona}")
            print(f"    -> {result.persona.id} {result.persona.name} ({result.persona.summary})\n")
        except DynamicPersonaError as exc:
            print(f"=== Dynamic persona generation failed, continuing with {len(personas)} personas: {exc} ===\n")

    agents_list = [
        SessionAgent(
            agent_id=f"agent-{preset.id}", persona=preset, adapter=build_adapter(llm_config)
        )
        for preset in personas
    ]
    agents_by_id = {a.agent_id: a for a in agents_list}
    rng = random.Random(args.seed) if args.seed is not None else random.Random()

    phase_boundaries: tuple[float, float] = tuple(args.phase_boundaries)  # type: ignore[assignment]
    eval_interval: int = args.eval_interval

    print(f"=== Theme: {args.theme} ===")
    print(f"=== Participants: {', '.join(f'{a.persona.name} ({a.agent_id})' for a in agents_list)} ===")
    print(f"=== Phase boundaries: diverge 0..{phase_boundaries[0]:.0%}  critique {phase_boundaries[0]:.0%}..{phase_boundaries[1]:.0%}  synthesize {phase_boundaries[1]:.0%}..100% ===")
    if eval_interval:
        print(f"=== Evaluation rounds every {eval_interval} turns ===")
    if args.compress:
        print("=== History compression (F8) enabled ===")
    print()

    # --- observers: render the session incrementally as BrainstormSession runs it ---
    seen_phase = {"current": None}

    def on_turn(ev: TurnEvent) -> None:
        if ev.phase != seen_phase["current"]:
            print(f"--- [Phase: {ev.phase}] ---")
            seen_phase["current"] = ev.phase
        if args.verbose:
            print(f"[turn {ev.turn_index} | phase={ev.phase}] bids (after phase weights):")
            for bid, raw in zip(ev.bids, ev.raw_bids):
                raw_ws, adj_ws = f"{raw.want_to_speak:.2f}", f"{bid.want_to_speak:.2f}"
                ws_note = f"{raw_ws}->{adj_ws}" if raw_ws != adj_ws else adj_ws
                print(
                    f"    {bid.agent_id}: want_to_speak={ws_note} "
                    f"want_to_pivot={bid.want_to_pivot} stance={bid.stance} summary={bid.summary!r}"
                )
            nudge_note = f", nudge={ev.decision.nudge!r}" if ev.decision.nudge else ""
            print(
                f"[turn {ev.turn_index}] facilitator -> next_speaker={ev.decision.next_speaker} "
                f"directive={ev.decision.directive}{nudge_note} reason={ev.decision.reason!r}"
            )
            print(
                f"[turn {ev.turn_index}] context: {ev.system_chars + ev.user_chars}c"
                f"  (system={ev.system_chars}c  history+directive={ev.user_chars}c)"
            )
        speaker_name = agents_by_id[ev.turn.agent_id].persona.name
        print(f"--- Turn {ev.turn.turn_id}: {speaker_name} ({ev.turn.agent_id}) [{ev.phase}] ---")
        print(ev.turn.original_text)
        print()

    def on_eval_round(ev_round) -> None:
        print(f"=== [Evaluation Round at turn {ev_round.at_turn}] ===")
        for vote in ev_round.votes:
            print(f"  {vote.agent_id}: best=turn{vote.best_turn_id}  worst=turn{vote.worst_turn_id}")
        if ev_round.featured_turn_ids:
            print(f"  → Featured: {ev_round.featured_turn_ids}")
        if ev_round.discarded_turn_ids:
            print(f"  → Discarded: {ev_round.discarded_turn_ids}")
        print()

    def on_convergence_round(cr) -> None:  # F17
        print(f"=== [Convergence Round {cr.round_index} at turn {cr.at_turn}] ===")
        print(f"  candidates: {cr.candidates}")
        print(f"  → survivors: {cr.survivors}")
        if cr.eliminated:
            print(f"  ✗ eliminated: {cr.eliminated}")
        print()

    session = BrainstormSession(
        agents=agents_list,
        turn_limit=args.turns,
        theme=args.theme,
        rng=rng,
        phase_boundaries=phase_boundaries,
        eval_interval=eval_interval,
        convergence_target=args.converge,  # F17 (0 = off)
        # F9 termination scoring is on by default (deterministic, no extra LLM cost).
        # F8 compression is opt-in (--compress) since it adds a summariser call per turn.
        summarizer_adapter=build_adapter(llm_config) if args.compress else None,
        on_turn=on_turn,
        on_eval_round=on_eval_round,
        on_convergence_round=on_convergence_round,
    )
    result = await session.run()
    turns = result.turns

    # Real turn count = last turn's id. len(turns) under-counts when F8
    # compression has compacted (merged) older turns in place.
    real_turn_count = turns[-1].turn_id if turns else 0
    print(f"=== Termination: {result.termination_reason} after {real_turn_count} turns ===")
    if result.featured_turn_ids:
        print(f"=== Featured ideas: turns {result.featured_turn_ids} ===")
    if result.discarded_turn_ids:
        print(f"=== Discarded ideas: turns {result.discarded_turn_ids} ===")

    # F17: progressive convergence summary (Web UI consumes result.convergence directly)
    if result.convergence is not None:
        conv = result.convergence
        print(f"\n=== Convergence (F17): {len(conv.rounds)} rounds → {len(conv.final_survivors)} survivors (target {conv.target}) ===")
        for n in conv.nodes:
            mark = "✓ alive" if n.status == "alive" else f"✗ round{n.eliminated_round}"
            print(f"  [{mark}] turn{n.turn_id} ({n.agent_id}, best={n.best_votes}/worst={n.worst_votes}): {n.summary}")
        print(f"  最終残存アイデア: turns {conv.final_survivors}")
        print("  （Web UIは result.convergence.mindmap() でマインドマップ用 nodes/edges を取得できます）")

    # F9: closing sequence (only runs when termination was score-driven)
    if result.facilitator_closing:
        print(f"\n=== Closing (F9) ===")
        print(f"  {result.facilitator_closing}")
        for ct in result.closing_turns:
            speaker_name = agents_by_id.get(ct.agent_id)
            name = speaker_name.persona.name if speaker_name else ct.agent_id
            print(f"  [{name}] {ct.original_text}")
        if result.suggested_next_theme:
            print(f"  → 次テーマ案: {result.suggested_next_theme}")

    # F16: post-session quality evaluation (LLM-as-judge)
    if args.evaluate and turns:
        print("\n=== Quality Evaluation (LLM judge) ===")
        # Reuse the first agent's adapter as the judge (same model/endpoint).
        judge = agents_list[0].adapter
        # Roster so the judge can assess persona_fidelity (who each agent is).
        agent_profiles = {
            a.agent_id: f"{a.persona.name}（{a.persona.summary}）" for a in agents_list
        }
        report = await evaluate_session_quality(judge, turns, args.theme, agent_profiles)
        if report.parse_failed:
            print(f"  (judge response could not be parsed)\n  {report.overall_comment}")
        else:
            print(f"  自然さ           (naturalness)    : {report.naturalness}/5  — {report.naturalness_comment}")
            print(f"  アイデア創出度   (idea_generation): {report.idea_generation}/5  — {report.idea_generation_comment}")
            print(f"  テーマ適合度     (theme_relevance): {report.theme_relevance}/5  — {report.theme_relevance_comment}")
            print(f"  ペルソナ忠実度   (persona_fidelity): {report.persona_fidelity}/5  — {report.persona_fidelity_comment}")
            print(f"  平均: {report.average_score}/5")
            print(f"\n  総評: {report.overall_comment}")
            if report.improvement_suggestions:
                print("  改善提案:")
                for s in report.improvement_suggestions:
                    print(f"    - {s}")

    # F10: post-session LLM-based idea/seed/insight extraction (section 8)
    if args.extract and turns:
        print("\n=== Idea Extraction (LLM, section 8) ===")
        extractor_adapter = agents_list[0].adapter

        def _warn_fallback(reason: str, raw: str) -> None:
            print(f"  [警告] LLM抽出のパースに失敗し、決定論プレースホルダにフォールバックしました。")
            print(f"         理由: {reason}")
            print(f"         応答の先頭: {raw[:200]!r}")

        extraction = await extract_ideas_llm(
            extractor_adapter, result, args.theme, on_fallback=_warn_fallback
        )
        print(f"  ideas={extraction.session_meta.total_ideas}  seeds={extraction.session_meta.total_seeds}  "
              f"insights={len(extraction.insights)}")
        print(f"  most_generative: {extraction.session_meta.most_generative_persona} "
              f"(stance={extraction.session_meta.most_generative_stance})")
        for idea in extraction.ideas:
            print(f"  [idea] {idea.summary}  (novelty={idea.novelty}/feasibility={idea.feasibility}"
                  f"/coverage={idea.coverage}/origin={idea.origin_stance})")
        for seed in extraction.seeds:
            print(f"  [seed] {seed}")
        for ins in extraction.insights:
            print(f"  [insight] {ins.summary} → {ins.implication}")
        print(f"  next theme: {extraction.session_meta.suggested_next_theme}")


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.list_personas:
        _list_personas()
        return
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
