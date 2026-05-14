#!/usr/bin/env python3
"""Scenario-based evaluation for the AI-pedia recommender."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import CHAPTERS_PATH, CHAPTER_CONCEPTS_PATH, PREREQS_PATH, QUIZZES_PATH, QUIZ_CONCEPTS_PATH
from src.embeddings import ChapterEmbedder
from src.mastery import UserState, update_mastery_from_quiz
from src.recommender import Recommendation, Recommender


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class ScenarioResult:
    scenario_id: str
    title: str
    description: str
    top_recommendations: list[str]
    checks: list[CheckResult]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)


@dataclass
class EvalContext:
    recommender: Recommender
    prereq_map: dict[str, set[str]]
    quizzes: pd.DataFrame
    quiz_concepts_map: dict[str, set[str]]


def build_set_mapping(df: pd.DataFrame, key_col: str, value_col: str) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for _, row in df.iterrows():
        mapping.setdefault(row[key_col], set()).add(row[value_col])
    return mapping


def load_eval_context() -> EvalContext:
    chapters = pd.read_csv(CHAPTERS_PATH)
    chapter_concepts = pd.read_csv(CHAPTER_CONCEPTS_PATH)
    prereqs = pd.read_csv(PREREQS_PATH)
    quizzes = pd.read_csv(QUIZZES_PATH)
    quiz_concepts = pd.read_csv(QUIZ_CONCEPTS_PATH)

    recommender = Recommender(
        chapters_df=chapters,
        prereqs_df=prereqs,
        chapter_concepts_df=chapter_concepts,
        embedder=ChapterEmbedder(),
    )
    quiz_concepts_map = build_set_mapping(quiz_concepts, "quiz_id", "concept_id")
    return EvalContext(
        recommender=recommender,
        prereq_map=recommender.prereq_map,
        quizzes=quizzes,
        quiz_concepts_map=quiz_concepts_map,
    )


def make_check(name: str, passed: bool, success_detail: str, failure_detail: str) -> CheckResult:
    return CheckResult(
        name=name,
        passed=passed,
        detail=success_detail if passed else failure_detail,
    )


def rec_ids(recs: list[Recommendation]) -> list[str]:
    return [rec.chapter_id for rec in recs]


def rec_lines(recs: list[Recommendation]) -> list[str]:
    return [
        f"{rec.chapter_id} | score={rec.score:.3f} | reasons={'; '.join(rec.reasons)}"
        for rec in recs
    ]


def all_recommendations_unlocked(
    recs: list[Recommendation],
    completed: set[str],
    prereq_map: dict[str, set[str]],
) -> tuple[bool, str]:
    invalid = [cid for cid in rec_ids(recs) if not prereq_map.get(cid, set()).issubset(completed)]
    if invalid:
        return False, f"Locked chapters appeared: {', '.join(invalid)}"
    return True, "All recommended chapters satisfy prerequisites."


def quiz_id_for_chapter(quizzes: pd.DataFrame, chapter_id: str, quiz_index: int = 0) -> str:
    chapter_quizzes = quizzes[quizzes["chapter_id"] == chapter_id]
    return chapter_quizzes.iloc[quiz_index]["quiz_id"]


def average_mastery(user: UserState, concept_ids: set[str]) -> float:
    user.ensure_concepts(concept_ids)
    return sum(user.concept_mastery[cid] for cid in concept_ids) / len(concept_ids)


def scenario_cold_start(ctx: EvalContext) -> ScenarioResult:
    user = UserState(user_id="scenario_cold_start")
    recs = ctx.recommender.recommend(user, k=5)
    ids = rec_ids(recs)
    unlocked_ok, unlocked_detail = all_recommendations_unlocked(recs, user.completed_chapters, ctx.prereq_map)
    starter_only = all(not ctx.prereq_map.get(cid, set()) for cid in ids)

    checks = [
        make_check(
            "A recommendation is produced",
            bool(recs),
            f"Returned {len(recs)} recommendation(s).",
            "No recommendation was returned for the cold-start learner.",
        ),
        make_check(
            "Only starter chapters are recommended",
            starter_only,
            "All recommended chapters have no prerequisites.",
            f"Non-starter chapters appeared in cold start: {ids}",
        ),
        make_check(
            "Top recommendation is the first foundation chapter",
            bool(recs) and ids[0] == "C1_CH1",
            "Top-1 recommendation is C1_CH1.",
            f"Expected C1_CH1 as top-1, got {ids[0] if ids else 'NONE'}.",
        ),
        make_check(
            "No prerequisite violations occur",
            unlocked_ok,
            unlocked_detail,
            unlocked_detail,
        ),
    ]

    return ScenarioResult(
        scenario_id="S1",
        title="Cold Start",
        description="New learner with no completed chapters and no quiz history.",
        top_recommendations=rec_lines(recs),
        checks=checks,
    )


def scenario_after_first_chapter(ctx: EvalContext) -> ScenarioResult:
    user = UserState(user_id="scenario_after_first_chapter")
    user.mark_chapter_complete("C1_CH1")
    recs = ctx.recommender.recommend(user, k=5)
    ids = rec_ids(recs)
    unlocked_ok, unlocked_detail = all_recommendations_unlocked(recs, user.completed_chapters, ctx.prereq_map)

    checks = [
        make_check(
            "Top recommendation follows the course sequence",
            bool(recs) and ids[0] == "C1_CH2",
            "Top-1 recommendation is the expected follow-up chapter C1_CH2.",
            f"Expected C1_CH2 as top-1, got {ids[0] if ids else 'NONE'}.",
        ),
        make_check(
            "Completed content is not re-recommended without weakness",
            "C1_CH1" not in ids,
            "Completed chapter C1_CH1 is hidden when mastery is neutral.",
            "C1_CH1 was recommended even though the learner has no weak concepts yet.",
        ),
        make_check(
            "Unlocked cross-course content can appear",
            "C5_CH1" in ids,
            "Cross-course chapter C5_CH1 appears after being unlocked by C1_CH1.",
            f"C5_CH1 did not appear in recommendations: {ids}",
        ),
        make_check(
            "Locked math content stays hidden",
            "C2_CH1" not in ids,
            "C2_CH1 is correctly withheld because C1_CH3 is not completed yet.",
            "C2_CH1 appeared before its prerequisite path was completed.",
        ),
        make_check(
            "No prerequisite violations occur",
            unlocked_ok,
            unlocked_detail,
            unlocked_detail,
        ),
    ]

    return ScenarioResult(
        scenario_id="S2",
        title="After First Chapter",
        description="Learner completes C1_CH1 and requests new recommendations.",
        top_recommendations=rec_lines(recs),
        checks=checks,
    )


def scenario_after_two_chapters(ctx: EvalContext) -> ScenarioResult:
    user = UserState(user_id="scenario_after_two_chapters")
    user.mark_chapter_complete("C1_CH1")
    user.mark_chapter_complete("C1_CH2")
    recs = ctx.recommender.recommend(user, k=5)
    ids = rec_ids(recs)
    unlocked_ok, unlocked_detail = all_recommendations_unlocked(recs, user.completed_chapters, ctx.prereq_map)

    checks = [
        make_check(
            "Top recommendation is the third chapter in the sequence",
            bool(recs) and ids[0] == "C1_CH3",
            "Top-1 recommendation is C1_CH3.",
            f"Expected C1_CH3 as top-1, got {ids[0] if ids else 'NONE'}.",
        ),
        make_check(
            "Previously completed chapters stay hidden",
            all(chapter_id not in ids for chapter_id in ("C1_CH1", "C1_CH2")),
            "Completed chapters are not re-recommended in the neutral state.",
            f"Completed chapters leaked back into recommendations: {ids}",
        ),
        make_check(
            "No prerequisite violations occur",
            unlocked_ok,
            unlocked_detail,
            unlocked_detail,
        ),
    ]

    return ScenarioResult(
        scenario_id="S3",
        title="After Two Chapters",
        description="Learner completes C1_CH1 and C1_CH2, then requests the next step.",
        top_recommendations=rec_lines(recs),
        checks=checks,
    )


def scenario_remedial_trigger(ctx: EvalContext) -> ScenarioResult:
    user = UserState(user_id="scenario_remedial_trigger")
    user.mark_chapter_complete("C1_CH1")
    quiz_id = quiz_id_for_chapter(ctx.quizzes, "C1_CH1")
    concept_ids = ctx.quiz_concepts_map[quiz_id]

    for _ in range(3):
        update_mastery_from_quiz(
            user,
            quiz_id,
            is_correct=False,
            quiz_concepts_map=ctx.quiz_concepts_map,
            chapter_id="C1_CH1",
        )

    recs = ctx.recommender.recommend(user, k=5)
    ids = rec_ids(recs)
    avg_mastery = average_mastery(user, concept_ids)
    top_reasons = recs[0].reasons if recs else []
    unlocked_ok, unlocked_detail = all_recommendations_unlocked(recs, user.completed_chapters, ctx.prereq_map)

    checks = [
        make_check(
            "Weak concept mastery drops below the review threshold",
            avg_mastery < 0.45,
            f"Average mastery for {sorted(concept_ids)} dropped to {avg_mastery:.3f}.",
            f"Average mastery stayed too high for a remedial trigger: {avg_mastery:.3f}.",
        ),
        make_check(
            "The completed weak chapter becomes top-1 review content",
            bool(recs) and ids[0] == "C1_CH1",
            "C1_CH1 becomes the top review recommendation.",
            f"Expected C1_CH1 as top-1 review item, got {ids[0] if ids else 'NONE'}.",
        ),
        make_check(
            "The recommendation explanation acknowledges review behavior",
            "Review weak concepts" in top_reasons,
            "Top recommendation explicitly includes the review reason.",
            f"Expected 'Review weak concepts' in top reasons, got {top_reasons}.",
        ),
        make_check(
            "No prerequisite violations occur",
            unlocked_ok,
            unlocked_detail,
            unlocked_detail,
        ),
    ]

    return ScenarioResult(
        scenario_id="S4",
        title="Remedial Trigger",
        description="Learner completes C1_CH1 and repeatedly fails its quiz to induce weak mastery.",
        top_recommendations=rec_lines(recs),
        checks=checks,
    )


def scenario_remedial_recovery(ctx: EvalContext) -> ScenarioResult:
    user = UserState(user_id="scenario_remedial_recovery")
    user.mark_chapter_complete("C1_CH1")
    quiz_id = quiz_id_for_chapter(ctx.quizzes, "C1_CH1")
    concept_ids = ctx.quiz_concepts_map[quiz_id]

    for _ in range(3):
        update_mastery_from_quiz(
            user,
            quiz_id,
            is_correct=False,
            quiz_concepts_map=ctx.quiz_concepts_map,
            chapter_id="C1_CH1",
        )
    for _ in range(2):
        update_mastery_from_quiz(
            user,
            quiz_id,
            is_correct=True,
            quiz_concepts_map=ctx.quiz_concepts_map,
            chapter_id="C1_CH1",
        )

    recs = ctx.recommender.recommend(user, k=5)
    ids = rec_ids(recs)
    avg_mastery = average_mastery(user, concept_ids)
    unlocked_ok, unlocked_detail = all_recommendations_unlocked(recs, user.completed_chapters, ctx.prereq_map)

    checks = [
        make_check(
            "Weak concept mastery recovers above the review threshold",
            avg_mastery > 0.45,
            f"Average mastery recovered to {avg_mastery:.3f}.",
            f"Average mastery did not recover enough: {avg_mastery:.3f}.",
        ),
        make_check(
            "The old review item disappears after recovery",
            "C1_CH1" not in ids,
            "C1_CH1 is no longer recommended once mastery recovers.",
            f"C1_CH1 still appears after recovery: {ids}",
        ),
        make_check(
            "The system returns to forward progression",
            bool(recs) and ids[0] == "C1_CH2",
            "Top-1 recommendation returns to C1_CH2.",
            f"Expected C1_CH2 as top-1 after recovery, got {ids[0] if ids else 'NONE'}.",
        ),
        make_check(
            "No prerequisite violations occur",
            unlocked_ok,
            unlocked_detail,
            unlocked_detail,
        ),
    ]

    return ScenarioResult(
        scenario_id="S5",
        title="Remedial Recovery",
        description="Learner first becomes weak on C1_CH1, then partially recovers mastery through correct answers.",
        top_recommendations=rec_lines(recs),
        checks=checks,
    )


def scenario_cross_course_unlock(ctx: EvalContext) -> ScenarioResult:
    user = UserState(user_id="scenario_cross_course_unlock")
    user.mark_chapter_complete("C1_CH1")
    user.mark_chapter_complete("C1_CH2")
    user.mark_chapter_complete("C1_CH3")
    recs = ctx.recommender.recommend(user, k=10)
    ids = rec_ids(recs)
    unlocked_ok, unlocked_detail = all_recommendations_unlocked(recs, user.completed_chapters, ctx.prereq_map)
    expected_unlocked = {"C5_CH1", "C2_CH1", "C6_CH1"}
    locked_controls = {"C2_CH2", "C3_CH1", "C4_CH1", "C6_CH2"}

    checks = [
        make_check(
            "Only newly unlocked cross-course starters remain",
            set(ids) == expected_unlocked,
            f"Recommendations match the expected unlocked frontier: {sorted(expected_unlocked)}.",
            f"Expected unlocked frontier {sorted(expected_unlocked)}, got {ids}.",
        ),
        make_check(
            "Deeper locked chapters remain hidden",
            all(chapter_id not in ids for chapter_id in locked_controls),
            "Locked downstream chapters are correctly withheld.",
            f"At least one locked control chapter leaked into results: {ids}",
        ),
        make_check(
            "No prerequisite violations occur",
            unlocked_ok,
            unlocked_detail,
            unlocked_detail,
        ),
    ]

    return ScenarioResult(
        scenario_id="S6",
        title="Cross-Course Unlock Frontier",
        description="Learner finishes the full C1 foundation path and should only see genuinely unlocked next-step chapters.",
        top_recommendations=rec_lines(recs),
        checks=checks,
    )


def run_scenarios(ctx: EvalContext) -> list[ScenarioResult]:
    scenario_functions: list[Callable[[EvalContext], ScenarioResult]] = [
        scenario_cold_start,
        scenario_after_first_chapter,
        scenario_after_two_chapters,
        scenario_remedial_trigger,
        scenario_remedial_recovery,
        scenario_cross_course_unlock,
    ]
    return [scenario_fn(ctx) for scenario_fn in scenario_functions]


def write_summary_csv(results: list[ScenarioResult], output_dir: Path) -> Path:
    path = output_dir / "scenario_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["scenario_id", "title", "status", "checks_passed", "checks_total", "top_1", "top_recommendations"]
        )
        for result in results:
            top_1 = result.top_recommendations[0] if result.top_recommendations else ""
            writer.writerow(
                [
                    result.scenario_id,
                    result.title,
                    "PASS" if result.passed else "FAIL",
                    sum(check.passed for check in result.checks),
                    len(result.checks),
                    top_1,
                    " || ".join(result.top_recommendations),
                ]
            )
    return path


def write_checks_csv(results: list[ScenarioResult], output_dir: Path) -> Path:
    path = output_dir / "scenario_checks.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scenario_id", "title", "check_name", "status", "detail"])
        for result in results:
            for check in result.checks:
                writer.writerow(
                    [
                        result.scenario_id,
                        result.title,
                        check.name,
                        "PASS" if check.passed else "FAIL",
                        check.detail,
                    ]
                )
    return path


def write_markdown_report(results: list[ScenarioResult], output_dir: Path) -> Path:
    path = output_dir / "scenario_results.md"
    passed_scenarios = sum(result.passed for result in results)
    total_scenarios = len(results)
    passed_checks = sum(check.passed for result in results for check in result.checks)
    total_checks = sum(len(result.checks) for result in results)

    lines = [
        "# Scenario Evaluation Results",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        f"Overall scenario pass rate: **{passed_scenarios}/{total_scenarios}**",
        f"Overall check pass rate: **{passed_checks}/{total_checks}**",
        "",
        "| Scenario | Status | Checks Passed | Top-1 Recommendation |",
        "| :--- | :--- | :--- | :--- |",
    ]

    for result in results:
        top_1 = result.top_recommendations[0] if result.top_recommendations else "NONE"
        lines.append(
            f"| {result.scenario_id} {result.title} | {'PASS' if result.passed else 'FAIL'} | "
            f"{sum(check.passed for check in result.checks)}/{len(result.checks)} | {top_1} |"
        )

    for result in results:
        lines.extend(
            [
                "",
                f"## {result.scenario_id}. {result.title}",
                "",
                result.description,
                "",
                f"Status: **{'PASS' if result.passed else 'FAIL'}**",
                "",
                "Top recommendations:",
            ]
        )
        for recommendation in result.top_recommendations:
            lines.append(f"- {recommendation}")
        lines.append("")
        lines.append("Checks:")
        for check in result.checks:
            marker = "PASS" if check.passed else "FAIL"
            lines.append(f"- [{marker}] {check.name}: {check.detail}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def print_console_summary(results: list[ScenarioResult]) -> None:
    passed_scenarios = sum(result.passed for result in results)
    total_scenarios = len(results)
    passed_checks = sum(check.passed for result in results for check in result.checks)
    total_checks = sum(len(result.checks) for result in results)

    print("Scenario evaluation complete.")
    print(f"Scenarios passed: {passed_scenarios}/{total_scenarios}")
    print(f"Checks passed:    {passed_checks}/{total_checks}")
    print("")

    for result in results:
        status = "PASS" if result.passed else "FAIL"
        top_1 = result.top_recommendations[0] if result.top_recommendations else "NONE"
        print(f"{result.scenario_id} {result.title}: {status}")
        print(f"  Top-1: {top_1}")
        for check in result.checks:
            marker = "PASS" if check.passed else "FAIL"
            print(f"  - {marker}: {check.name}")
        print("")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run scenario-based evaluation for the AI-pedia recommender.")
    parser.add_argument(
        "--output-dir",
        default="evaluation_outputs",
        help="Directory used to save markdown and CSV evaluation artifacts.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = ROOT_DIR / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_eval_context()
    results = run_scenarios(ctx)

    summary_csv = write_summary_csv(results, output_dir)
    checks_csv = write_checks_csv(results, output_dir)
    markdown_report = write_markdown_report(results, output_dir)
    print_console_summary(results)
    print(f"Saved markdown report to: {markdown_report}")
    print(f"Saved scenario summary to: {summary_csv}")
    print(f"Saved check-level details to: {checks_csv}")

    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
