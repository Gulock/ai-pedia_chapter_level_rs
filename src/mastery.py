# src/mastery.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

WEAK_MASTERY_THRESHOLD = 0.55
RECENT_FAILURE_WINDOW = 8

@dataclass
class UserState:
    user_id: str
    completed_chapters: Set[str] = field(default_factory=set)
    completed_sequence: List[str] = field(default_factory=list)
    last_completed_chapter: str | None = None
    # concept_id -> mastery score in [0,1]
    concept_mastery: Dict[str, float] = field(default_factory=dict)
    attempted_quizzes: Set[str] = field(default_factory=set)
    recent_failed_quizzes: List[str] = field(default_factory=list)
    recent_failed_concepts: Set[str] = field(default_factory=set)
    last_failed_chapter: str | None = None

    def ensure_concepts(self, concept_ids):
        for cid in concept_ids:
            self.concept_mastery.setdefault(cid, 0.5)  # 初始 0.5 中性值

    def mark_chapter_complete(self, chapter_id: str):
        self.completed_chapters.add(chapter_id)
        if not self.completed_sequence or self.completed_sequence[-1] != chapter_id:
            self.completed_sequence.append(chapter_id)
        self.last_completed_chapter = chapter_id

    def mark_quiz_attempt(self, quiz_id: str):
        self.attempted_quizzes.add(quiz_id)

    def record_failed_concepts(self, concept_ids: Set[str], quiz_id: str, chapter_id: str | None = None):
        self.recent_failed_concepts.update(concept_ids)
        self.recent_failed_quizzes.append(quiz_id)
        self.recent_failed_quizzes = self.recent_failed_quizzes[-RECENT_FAILURE_WINDOW:]
        if chapter_id is not None:
            self.last_failed_chapter = chapter_id

    def clear_recovered_concepts(self, concept_ids: Set[str], chapter_id: str | None = None):
        for cid in concept_ids:
            if self.concept_mastery.get(cid, 0.5) >= WEAK_MASTERY_THRESHOLD:
                self.recent_failed_concepts.discard(cid)

        if chapter_id is not None and self.last_failed_chapter == chapter_id:
            has_unresolved_failure = any(
                cid in self.recent_failed_concepts for cid in concept_ids
            )
            if not has_unresolved_failure:
                self.last_failed_chapter = None

def update_mastery_from_quiz(
    user_state: UserState,
    quiz_id: str,
    is_correct: bool,
    quiz_concepts_map: dict,
    alpha: float = 0.3,
    chapter_id: str | None = None,
):
    """
    简单的掌握度更新：
    correct: m <- m + alpha * (1 - m)
    wrong:   m <- m * (1 - alpha)
    """
    concept_ids = quiz_concepts_map.get(quiz_id, set())
    user_state.ensure_concepts(concept_ids)
    user_state.mark_quiz_attempt(quiz_id)

    for cid in concept_ids:
        m = user_state.concept_mastery[cid]
        if is_correct:
            m = m + alpha * (1 - m)
        else:
            m = m * (1 - alpha)
        user_state.concept_mastery[cid] = m

    if is_correct:
        user_state.clear_recovered_concepts(concept_ids, chapter_id=chapter_id)
    else:
        user_state.record_failed_concepts(concept_ids, quiz_id=quiz_id, chapter_id=chapter_id)
