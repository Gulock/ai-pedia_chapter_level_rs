#!/usr/bin/env python3
"""Offline agent-based evaluation for the AI-pedia recommender."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import CHAPTERS_PATH, CHAPTER_CONCEPTS_PATH, PREREQS_PATH, QUIZZES_PATH, QUIZ_CONCEPTS_PATH
from src.embeddings import ChapterEmbedder
from src.mastery import UserState, update_mastery_from_quiz
from src.recommender import Recommendation, Recommender


@dataclass
class EvalContext:
    recommender: Recommender
    chapters_df: pd.DataFrame
    quizzes_df: pd.DataFrame
    chapter_concepts_map: dict[str, set[str]]
    chapter_quizzes_map: dict[str, list[str]]
    quiz_concepts_map: dict[str, set[str]]
    prereq_map: dict[str, set[str]]
    all_chapter_ids: list[str]
    total_chapters: int


@dataclass
class AlgorithmVariant:
    name: str
    description: str
    use_random_scores: bool = False
    enforce_prereqs: bool = False
    use_weakness_bonus: bool = False
    use_recent_failure_bonus: bool = False
    allow_review_override: bool = False
    use_followup_bonus: bool = False
    use_continuity_bonus: bool = False


@dataclass
class PendingFailure:
    concepts: set[str]
    cycles_waited: int = 0


@dataclass
class AggregateMetrics:
    recommendation_cycles: int = 0
    recommended_items: int = 0
    invalid_items: int = 0
    sequence_hits: int = 0
    sequence_opportunities: int = 0
    fail_events: int = 0
    weak_hits_at_k: int = 0
    resolved_rrt: list[int] = field(default_factory=list)
    unresolved_fail_events: int = 0
    recommended_chapters: set[str] = field(default_factory=set)
    turns: int = 0

    def merge(self, other: "AggregateMetrics") -> None:
        self.recommendation_cycles += other.recommendation_cycles
        self.recommended_items += other.recommended_items
        self.invalid_items += other.invalid_items
        self.sequence_hits += other.sequence_hits
        self.sequence_opportunities += other.sequence_opportunities
        self.fail_events += other.fail_events
        self.weak_hits_at_k += other.weak_hits_at_k
        self.resolved_rrt.extend(other.resolved_rrt)
        self.unresolved_fail_events += other.unresolved_fail_events
        self.recommended_chapters.update(other.recommended_chapters)
        self.turns += other.turns


@dataclass
class EpisodeResult:
    algorithm_name: str
    agent_name: str
    run_id: int
    metrics: AggregateMetrics
    logs: list[dict[str, object]]


def build_set_mapping(df: pd.DataFrame, key_col: str, value_col: str) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for _, row in df.iterrows():
        mapping.setdefault(row[key_col], set()).add(row[value_col])
    return mapping


def build_list_mapping(df: pd.DataFrame, key_col: str, value_col: str) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        mapping.setdefault(row[key_col], []).append(row[value_col])
    return mapping


def load_eval_context() -> EvalContext:
    chapters_df = pd.read_csv(CHAPTERS_PATH)
    chapter_concepts_df = pd.read_csv(CHAPTER_CONCEPTS_PATH)
    prereqs_df = pd.read_csv(PREREQS_PATH)
    quizzes_df = pd.read_csv(QUIZZES_PATH)
    quiz_concepts_df = pd.read_csv(QUIZ_CONCEPTS_PATH)

    recommender = Recommender(
        chapters_df=chapters_df,
        prereqs_df=prereqs_df,
        chapter_concepts_df=chapter_concepts_df,
        embedder=ChapterEmbedder(),
    )

    chapter_concepts_map = build_set_mapping(chapter_concepts_df, "chapter_id", "concept_id")
    chapter_quizzes_map = build_list_mapping(quizzes_df, "chapter_id", "quiz_id")
    quiz_concepts_map = build_set_mapping(quiz_concepts_df, "quiz_id", "concept_id")

    return EvalContext(
        recommender=recommender,
        chapters_df=chapters_df,
        quizzes_df=quizzes_df,
        chapter_concepts_map=chapter_concepts_map,
        chapter_quizzes_map=chapter_quizzes_map,
        quiz_concepts_map=quiz_concepts_map,
        prereq_map=recommender.prereq_map,
        all_chapter_ids=chapters_df["chapter_id"].tolist(),
        total_chapters=len(chapters_df),
    )


def make_variant_recommendations(
    ctx: EvalContext,
    variant: AlgorithmVariant,
    user: UserState,
    rng: random.Random,
    k: int,
) -> list[Recommendation]:
    if variant.use_random_scores:
        completed = set(user.completed_chapters)
        candidates: list[tuple[str, float, list[str]]] = []
        for cid in ctx.all_chapter_ids:
            if cid in completed:
                continue
            if variant.enforce_prereqs and not ctx.recommender._all_prereqs_satisfied(cid, completed):
                continue
            candidates.append((cid, rng.random(), ["Random baseline"]))
        candidates.sort(key=lambda item: item[1], reverse=True)
        return [
            Recommendation(
                chapter_id=cid,
                title=ctx.recommender.id2title.get(cid, cid),
                score=float(score),
                reasons=reasons,
            )
            for cid, score, reasons in candidates[:k]
        ]

    if variant.name == "Full Hybrid":
        return ctx.recommender.recommend(user_state=user, k=k)
    return ctx.recommender.recommend(
        user_state=user,
        k=k,
        use_prereq_filter=variant.enforce_prereqs,
        use_weakness_bonus=variant.use_weakness_bonus,
        allow_review_override=variant.allow_review_override,
        use_followup_bonus=variant.use_followup_bonus,
        use_continuity_bonus=variant.use_continuity_bonus,
        use_recent_failure_bonus=variant.use_recent_failure_bonus,
    )


def available_unlocked_chapters(ctx: EvalContext, user: UserState, include_completed: bool = False) -> list[str]:
    completed = set(user.completed_chapters)
    available: list[str] = []
    for cid in ctx.all_chapter_ids:
        if not include_completed and cid in completed:
            continue
        if ctx.prereq_map.get(cid, set()).issubset(completed):
            available.append(cid)
    return available


def recommendation_contains_concepts(
    recs: list[Recommendation],
    concept_ids: set[str],
    chapter_concepts_map: dict[str, set[str]],
) -> bool:
    return any(chapter_concepts_map.get(rec.chapter_id, set()) & concept_ids for rec in recs)


def record_recommendation_cycle(
    metrics: AggregateMetrics,
    recs: list[Recommendation],
    completed: set[str],
    prereq_map: dict[str, set[str]],
) -> int:
    invalid = 0
    for rec in recs:
        metrics.recommended_chapters.add(rec.chapter_id)
        if not prereq_map.get(rec.chapter_id, set()).issubset(completed):
            invalid += 1
    metrics.recommendation_cycles += 1
    metrics.recommended_items += len(recs)
    metrics.invalid_items += invalid
    return invalid


class SimulatedAgent:
    name: str
    description: str
    max_turns: int

    def __init__(self, name: str, description: str, max_turns: int = 6):
        self.name = name
        self.description = description
        self.max_turns = max_turns

    def init_state(self) -> dict[str, object]:
        return {"chapter_attempts": {}}

    def expected_next(self, ctx: EvalContext, user: UserState, state: dict[str, object]) -> str | None:
        return None

    def choose_chapter(
        self,
        ctx: EvalContext,
        user: UserState,
        state: dict[str, object],
        pre_recs: list[Recommendation],
        rng: random.Random,
    ) -> str | None:
        if pre_recs:
            return pre_recs[0].chapter_id
        unlocked = available_unlocked_chapters(ctx, user)
        return unlocked[0] if unlocked else None

    def quiz_outcomes(
        self,
        ctx: EvalContext,
        user: UserState,
        state: dict[str, object],
        chapter_id: str,
        rng: random.Random,
    ) -> list[tuple[str, bool]]:
        return [(quiz_id, True) for quiz_id in ctx.chapter_quizzes_map.get(chapter_id, [])]

    def is_finished(self, ctx: EvalContext, user: UserState, state: dict[str, object]) -> bool:
        return False


class PlannedPathAgent(SimulatedAgent):
    def __init__(self, name: str, description: str, plan: list[str], max_turns: int = 6):
        super().__init__(name=name, description=description, max_turns=max_turns)
        self.plan = plan

    def next_planned_chapter(self, user: UserState) -> str | None:
        for chapter_id in self.plan:
            if chapter_id not in user.completed_chapters:
                return chapter_id
        return None

    def expected_next(self, ctx: EvalContext, user: UserState, state: dict[str, object]) -> str | None:
        return self.next_planned_chapter(user)

    def is_finished(self, ctx: EvalContext, user: UserState, state: dict[str, object]) -> bool:
        return self.next_planned_chapter(user) is None


class LinearLearner(PlannedPathAgent):
    def choose_chapter(
        self,
        ctx: EvalContext,
        user: UserState,
        state: dict[str, object],
        pre_recs: list[Recommendation],
        rng: random.Random,
    ) -> str | None:
        target = self.next_planned_chapter(user)
        if target is None:
            return None
        if target in {rec.chapter_id for rec in pre_recs}:
            return target
        if target in available_unlocked_chapters(ctx, user):
            return target
        return pre_recs[0].chapter_id if pre_recs else None


class GoalDrivenLearner(PlannedPathAgent):
    def choose_chapter(
        self,
        ctx: EvalContext,
        user: UserState,
        state: dict[str, object],
        pre_recs: list[Recommendation],
        rng: random.Random,
    ) -> str | None:
        remaining_plan = [chapter for chapter in self.plan if chapter not in user.completed_chapters]
        for chapter_id in remaining_plan:
            if chapter_id in {rec.chapter_id for rec in pre_recs}:
                return chapter_id
        target = self.next_planned_chapter(user)
        if target and target in available_unlocked_chapters(ctx, user):
            return target
        return pre_recs[0].chapter_id if pre_recs else None


class WeakLearner(PlannedPathAgent):
    def __init__(
        self,
        name: str,
        description: str,
        plan: list[str],
        weak_targets: set[str],
        max_turns: int = 8,
    ):
        super().__init__(name=name, description=description, plan=plan, max_turns=max_turns)
        self.weak_targets = weak_targets

    def expected_next(self, ctx: EvalContext, user: UserState, state: dict[str, object]) -> str | None:
        return None

    def choose_chapter(
        self,
        ctx: EvalContext,
        user: UserState,
        state: dict[str, object],
        pre_recs: list[Recommendation],
        rng: random.Random,
    ) -> str | None:
        if pre_recs:
            return pre_recs[0].chapter_id
        target = self.next_planned_chapter(user)
        if target and target in available_unlocked_chapters(ctx, user):
            return target
        return None

    def quiz_outcomes(
        self,
        ctx: EvalContext,
        user: UserState,
        state: dict[str, object],
        chapter_id: str,
        rng: random.Random,
    ) -> list[tuple[str, bool]]:
        attempts: dict[str, int] = state.setdefault("chapter_attempts", {})  # type: ignore[assignment]
        attempts[chapter_id] = attempts.get(chapter_id, 0) + 1

        quiz_ids = ctx.chapter_quizzes_map.get(chapter_id, [])
        outcomes: list[tuple[str, bool]] = []
        if chapter_id in self.weak_targets and attempts[chapter_id] == 1 and quiz_ids:
            for idx, quiz_id in enumerate(quiz_ids):
                outcomes.append((quiz_id, False if idx == 0 else True))
            return outcomes

        return [(quiz_id, True) for quiz_id in quiz_ids]

    def is_finished(self, ctx: EvalContext, user: UserState, state: dict[str, object]) -> bool:
        if self.next_planned_chapter(user) is not None:
            return False
        attempts: dict[str, int] = state.get("chapter_attempts", {})  # type: ignore[assignment]
        return all(attempts.get(chapter_id, 0) >= 2 for chapter_id in self.weak_targets)


def default_algorithms() -> list[AlgorithmVariant]:
    return [
        AlgorithmVariant(
            name="Random",
            description="Randomly rank unlocked chapters.",
            use_random_scores=True,
            enforce_prereqs=True,
        ),
        AlgorithmVariant(
            name="Content-Only",
            description="Rank chapters by TF-IDF profile similarity without prerequisite filtering.",
        ),
        AlgorithmVariant(
            name="Content + Prereqs",
            description="Rank by content similarity and filter out locked chapters.",
            enforce_prereqs=True,
        ),
        AlgorithmVariant(
            name="Full Hybrid",
            description="Current deployed recommender with structure, mastery review, and continuity bonus.",
            enforce_prereqs=True,
            use_weakness_bonus=True,
            use_recent_failure_bonus=True,
            allow_review_override=True,
            use_followup_bonus=True,
            use_continuity_bonus=True,
        ),
        AlgorithmVariant(
            name="Hybrid w/o Weakness",
            description="Hybrid without weakness-aware review or remedial boost.",
            enforce_prereqs=True,
            use_followup_bonus=True,
            use_continuity_bonus=True,
        ),
        AlgorithmVariant(
            name="Hybrid w/o Continuity",
            description="Hybrid without course continuity bonus.",
            enforce_prereqs=True,
            use_weakness_bonus=True,
            use_recent_failure_bonus=True,
            allow_review_override=True,
            use_followup_bonus=True,
        ),
        AlgorithmVariant(
            name="Hybrid w/o Review Override",
            description="Hybrid that keeps completed chapters filtered even when mastery is weak.",
            enforce_prereqs=True,
            use_weakness_bonus=True,
            use_recent_failure_bonus=True,
            use_followup_bonus=True,
            use_continuity_bonus=True,
        ),
    ]


def default_agents() -> list[SimulatedAgent]:
    return [
        LinearLearner(
            name="Linear Learner",
            description="Follows a structured learning path from AI basics into math foundations.",
            plan=["C1_CH1", "C1_CH2", "C1_CH3", "C2_CH1", "C2_CH2", "C2_CH3"],
            max_turns=6,
        ),
        WeakLearner(
            name="Struggling Learner",
            description="Follows recommendations but initially fails quizzes on selected weak chapters.",
            plan=["C1_CH1", "C1_CH2", "C1_CH3"],
            weak_targets={"C1_CH1", "C1_CH2"},
            max_turns=8,
        ),
        GoalDrivenLearner(
            name="Goal-Driven Learner",
            description="Tries to reach the practical ML workflow course as quickly as prerequisites allow.",
            plan=["C1_CH1", "C1_CH2", "C1_CH3", "C6_CH1", "C6_CH2", "C6_CH3"],
            max_turns=6,
        ),
    ]


def simulate_episode(
    ctx: EvalContext,
    algorithm: AlgorithmVariant,
    agent: SimulatedAgent,
    top_k: int,
    seed: int,
    run_id: int,
) -> EpisodeResult:
    rng = random.Random(seed)
    user = UserState(user_id=f"{agent.name}_{algorithm.name}_{run_id}")
    agent_state = agent.init_state()
    metrics = AggregateMetrics()
    logs: list[dict[str, object]] = []
    pending_failures: list[PendingFailure] = []

    for turn in range(1, agent.max_turns + 1):
        completed_before = set(user.completed_chapters)
        pre_recs = make_variant_recommendations(ctx, algorithm, user, rng, top_k)
        invalid_pre = record_recommendation_cycle(metrics, pre_recs, completed_before, ctx.prereq_map)

        still_pending: list[PendingFailure] = []
        for pending in pending_failures:
            pending.cycles_waited += 1
            if recommendation_contains_concepts(pre_recs, pending.concepts, ctx.chapter_concepts_map):
                metrics.resolved_rrt.append(pending.cycles_waited)
            else:
                still_pending.append(pending)
        pending_failures = still_pending

        expected_next = agent.expected_next(ctx, user, agent_state)
        if expected_next is not None:
            metrics.sequence_opportunities += 1
            if pre_recs and pre_recs[0].chapter_id == expected_next:
                metrics.sequence_hits += 1

        chosen_chapter = agent.choose_chapter(ctx, user, agent_state, pre_recs, rng)
        if chosen_chapter is None:
            break

        user.mark_chapter_complete(chosen_chapter)
        quiz_outcomes = agent.quiz_outcomes(ctx, user, agent_state, chosen_chapter, rng)
        fail_concept_sets: list[set[str]] = []

        for quiz_id, is_correct in quiz_outcomes:
            update_mastery_from_quiz(
                user,
                quiz_id,
                is_correct,
                ctx.quiz_concepts_map,
                chapter_id=chosen_chapter,
            )
            if not is_correct:
                fail_concept_sets.append(ctx.quiz_concepts_map.get(quiz_id, set()))

        completed_after = set(user.completed_chapters)
        post_recs = make_variant_recommendations(ctx, algorithm, user, rng, top_k)
        invalid_post = record_recommendation_cycle(metrics, post_recs, completed_after, ctx.prereq_map)

        immediate_review_hits = 0
        fail_concepts_serialized: list[str] = []
        for concept_set in fail_concept_sets:
            metrics.fail_events += 1
            fail_concepts_serialized.append("|".join(sorted(concept_set)))
            if recommendation_contains_concepts(post_recs, concept_set, ctx.chapter_concepts_map):
                metrics.weak_hits_at_k += 1
                metrics.resolved_rrt.append(0)
                immediate_review_hits += 1
            else:
                pending_failures.append(PendingFailure(concepts=set(concept_set)))

        metrics.turns += 1
        logs.append(
            {
                "algorithm": algorithm.name,
                "agent": agent.name,
                "run_id": run_id,
                "turn": turn,
                "expected_next": expected_next or "",
                "chosen_chapter": chosen_chapter,
                "pre_top_1": pre_recs[0].chapter_id if pre_recs else "",
                "pre_recommendations": " || ".join(format_recommendation_line(pre_recs)),
                "pre_invalid_count": invalid_pre,
                "quiz_outcomes": " | ".join(
                    f"{quiz_id}:{'pass' if is_correct else 'fail'}" for quiz_id, is_correct in quiz_outcomes
                ),
                "failed_concepts": " ; ".join(fail_concepts_serialized),
                "post_top_1": post_recs[0].chapter_id if post_recs else "",
                "post_recommendations": " || ".join(format_recommendation_line(post_recs)),
                "post_invalid_count": invalid_post,
                "immediate_review_hits": immediate_review_hits,
                "pending_failures_after_turn": len(pending_failures),
            }
        )

        if agent.is_finished(ctx, user, agent_state):
            break

    metrics.unresolved_fail_events += len(pending_failures)
    return EpisodeResult(
        algorithm_name=algorithm.name,
        agent_name=agent.name,
        run_id=run_id,
        metrics=metrics,
        logs=logs,
    )


def format_recommendation_line(recs: list[Recommendation]) -> list[str]:
    return [
        f"{rec.chapter_id} (score={rec.score:.3f}; reasons={'; '.join(rec.reasons)})"
        for rec in recs
    ]


def effective_runs_for_algorithm(algorithm: AlgorithmVariant, requested_runs: int) -> int:
    return requested_runs if algorithm.use_random_scores else 1


def metric_ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def metric_mean(values: Iterable[int]) -> float | None:
    values = list(values)
    if not values:
        return None
    return sum(values) / len(values)


def collect_results(
    ctx: EvalContext,
    algorithms: list[AlgorithmVariant],
    agents: list[SimulatedAgent],
    top_k: int,
    runs_per_agent: int,
    seed: int,
) -> list[EpisodeResult]:
    results: list[EpisodeResult] = []
    for algorithm_index, algorithm in enumerate(algorithms):
        runs = effective_runs_for_algorithm(algorithm, runs_per_agent)
        for agent_index, agent in enumerate(agents):
            for run_id in range(1, runs + 1):
                episode_seed = seed + algorithm_index * 1000 + agent_index * 100 + run_id
                results.append(
                    simulate_episode(
                        ctx=ctx,
                        algorithm=algorithm,
                        agent=agent,
                        top_k=top_k,
                        seed=episode_seed,
                        run_id=run_id,
                    )
                )
    return results


def aggregate_by_algorithm_agent(results: list[EpisodeResult]) -> dict[tuple[str, str], AggregateMetrics]:
    grouped: dict[tuple[str, str], AggregateMetrics] = {}
    for result in results:
        key = (result.algorithm_name, result.agent_name)
        grouped.setdefault(key, AggregateMetrics()).merge(result.metrics)
    return grouped


def aggregate_by_algorithm(results: list[EpisodeResult]) -> dict[str, AggregateMetrics]:
    grouped: dict[str, AggregateMetrics] = {}
    for result in results:
        grouped.setdefault(result.algorithm_name, AggregateMetrics()).merge(result.metrics)
    return grouped


def summarize_metric_row(metrics: AggregateMetrics, total_chapters: int) -> dict[str, object]:
    return {
        "pvr": metric_ratio(metrics.invalid_items, metrics.recommended_items),
        "sequence_adherence": metric_ratio(metrics.sequence_hits, metrics.sequence_opportunities),
        "weak_concept_recall_at_k": metric_ratio(metrics.weak_hits_at_k, metrics.fail_events),
        "avg_remedial_response_time": metric_mean(metrics.resolved_rrt),
        "coverage": metric_ratio(len(metrics.recommended_chapters), total_chapters),
        "unresolved_fail_events": metrics.unresolved_fail_events,
        "fail_events": metrics.fail_events,
        "turns": metrics.turns,
        "recommendation_cycles": metrics.recommendation_cycles,
    }


def fmt_metric(value: float | None, pct: bool = False) -> str:
    if value is None:
        return "NA"
    if pct:
        return f"{value * 100:.1f}%"
    return f"{value:.3f}"


def write_summary_csv(
    results: list[EpisodeResult],
    output_dir: Path,
    total_chapters: int,
) -> tuple[Path, Path]:
    by_algorithm_agent = aggregate_by_algorithm_agent(results)
    by_algorithm = aggregate_by_algorithm(results)

    agent_path = output_dir / "agent_metrics_by_agent.csv"
    with agent_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "algorithm",
                "agent",
                "pvr",
                "sequence_adherence",
                "weak_concept_recall_at_k",
                "avg_remedial_response_time",
                "coverage",
                "fail_events",
                "unresolved_fail_events",
                "turns",
                "recommendation_cycles",
            ]
        )
        for (algorithm_name, agent_name), metrics in sorted(by_algorithm_agent.items()):
            row = summarize_metric_row(metrics, total_chapters)
            writer.writerow(
                [
                    algorithm_name,
                    agent_name,
                    row["pvr"],
                    row["sequence_adherence"],
                    row["weak_concept_recall_at_k"],
                    row["avg_remedial_response_time"],
                    row["coverage"],
                    row["fail_events"],
                    row["unresolved_fail_events"],
                    row["turns"],
                    row["recommendation_cycles"],
                ]
            )

    overall_path = output_dir / "agent_metrics_overall.csv"
    with overall_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "algorithm",
                "pvr",
                "sequence_adherence",
                "weak_concept_recall_at_k",
                "avg_remedial_response_time",
                "coverage",
                "fail_events",
                "unresolved_fail_events",
                "turns",
                "recommendation_cycles",
            ]
        )
        for algorithm_name, metrics in sorted(by_algorithm.items()):
            row = summarize_metric_row(metrics, total_chapters)
            writer.writerow(
                [
                    algorithm_name,
                    row["pvr"],
                    row["sequence_adherence"],
                    row["weak_concept_recall_at_k"],
                    row["avg_remedial_response_time"],
                    row["coverage"],
                    row["fail_events"],
                    row["unresolved_fail_events"],
                    row["turns"],
                    row["recommendation_cycles"],
                ]
            )

    return agent_path, overall_path


def write_episode_logs_csv(results: list[EpisodeResult], output_dir: Path) -> Path:
    path = output_dir / "agent_episode_logs.csv"
    fieldnames = [
        "algorithm",
        "agent",
        "run_id",
        "turn",
        "expected_next",
        "chosen_chapter",
        "pre_top_1",
        "pre_recommendations",
        "pre_invalid_count",
        "quiz_outcomes",
        "failed_concepts",
        "post_top_1",
        "post_recommendations",
        "post_invalid_count",
        "immediate_review_hits",
        "pending_failures_after_turn",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            for log_row in result.logs:
                writer.writerow(log_row)
    return path


def write_markdown_report(
    results: list[EpisodeResult],
    algorithms: list[AlgorithmVariant],
    agents: list[SimulatedAgent],
    output_dir: Path,
    total_chapters: int,
    top_k: int,
    runs_per_agent: int,
) -> Path:
    by_algorithm = aggregate_by_algorithm(results)
    by_algorithm_agent = aggregate_by_algorithm_agent(results)
    path = output_dir / "agent_results.md"

    lines = [
        "# Agent-Based Evaluation Results",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        f"Top-K used for ranking metrics: **{top_k}**",
        f"Requested random runs per agent: **{runs_per_agent}**",
        "",
        "## What This Script Evaluates",
        "",
        "This evaluation simulates multiple learner types against several recommendation strategies.",
        "It is used to compare algorithms on objective offline metrics such as prerequisite validity,",
        "sequence adherence, weak-concept recall, remedial response time, and catalog coverage.",
        "",
        "## Algorithms",
        "",
    ]
    for algorithm in algorithms:
        lines.append(f"- **{algorithm.name}**: {algorithm.description}")
    lines.extend(["", "## Agents", ""])
    for agent in agents:
        lines.append(f"- **{agent.name}**: {agent.description}")

    lines.extend(
        [
            "",
            "## Overall Metrics by Algorithm",
            "",
            "| Algorithm | PVR | SA | WCR@K | Avg RRT | Coverage | Unresolved Fails |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for algorithm in algorithms:
        metrics = by_algorithm[algorithm.name]
        row = summarize_metric_row(metrics, total_chapters)
        lines.append(
            f"| {algorithm.name} | {fmt_metric(row['pvr'], pct=True)} | "
            f"{fmt_metric(row['sequence_adherence'], pct=True)} | "
            f"{fmt_metric(row['weak_concept_recall_at_k'], pct=True)} | "
            f"{fmt_metric(row['avg_remedial_response_time'])} | "
            f"{fmt_metric(row['coverage'], pct=True)} | {row['unresolved_fail_events']} |"
        )

    lines.extend(["", "## Metrics by Algorithm and Agent", ""])
    lines.append("| Algorithm | Agent | PVR | SA | WCR@K | Avg RRT | Coverage |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for algorithm in algorithms:
        for agent in agents:
            metrics = by_algorithm_agent[(algorithm.name, agent.name)]
            row = summarize_metric_row(metrics, total_chapters)
            lines.append(
                f"| {algorithm.name} | {agent.name} | {fmt_metric(row['pvr'], pct=True)} | "
                f"{fmt_metric(row['sequence_adherence'], pct=True)} | "
                f"{fmt_metric(row['weak_concept_recall_at_k'], pct=True)} | "
                f"{fmt_metric(row['avg_remedial_response_time'])} | "
                f"{fmt_metric(row['coverage'], pct=True)} |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def print_console_summary(results: list[EpisodeResult], total_chapters: int) -> None:
    by_algorithm = aggregate_by_algorithm(results)
    print("Agent-based evaluation complete.")
    print("")
    for algorithm_name, metrics in sorted(by_algorithm.items()):
        row = summarize_metric_row(metrics, total_chapters)
        print(
            f"{algorithm_name}: "
            f"PVR={fmt_metric(row['pvr'], pct=True)}, "
            f"SA={fmt_metric(row['sequence_adherence'], pct=True)}, "
            f"WCR@K={fmt_metric(row['weak_concept_recall_at_k'], pct=True)}, "
            f"Avg RRT={fmt_metric(row['avg_remedial_response_time'])}, "
            f"Coverage={fmt_metric(row['coverage'], pct=True)}, "
            f"Unresolved fails={row['unresolved_fail_events']}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run agent-based evaluation for the AI-pedia recommender.")
    parser.add_argument(
        "--output-dir",
        default="evaluation_outputs",
        help="Directory used to save evaluation outputs.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Recommendation list size used for evaluation metrics.",
    )
    parser.add_argument(
        "--runs-per-agent",
        type=int,
        default=10,
        help="Number of stochastic runs for algorithms that use randomness.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for reproducible evaluation.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = ROOT_DIR / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_eval_context()
    algorithms = default_algorithms()
    agents = default_agents()
    results = collect_results(
        ctx=ctx,
        algorithms=algorithms,
        agents=agents,
        top_k=args.top_k,
        runs_per_agent=args.runs_per_agent,
        seed=args.seed,
    )

    agent_csv, overall_csv = write_summary_csv(results, output_dir, ctx.total_chapters)
    logs_csv = write_episode_logs_csv(results, output_dir)
    report_md = write_markdown_report(
        results=results,
        algorithms=algorithms,
        agents=agents,
        output_dir=output_dir,
        total_chapters=ctx.total_chapters,
        top_k=args.top_k,
        runs_per_agent=args.runs_per_agent,
    )
    print_console_summary(results, ctx.total_chapters)
    print("")
    print(f"Saved markdown report to: {report_md}")
    print(f"Saved per-agent metrics to: {agent_csv}")
    print(f"Saved overall metrics to: {overall_csv}")
    print(f"Saved episode logs to: {logs_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
