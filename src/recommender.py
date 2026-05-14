# src/recommender.py
from dataclasses import dataclass
from typing import List, Dict, Tuple
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .embeddings import ChapterEmbedder
from .data_loader import (
    get_prereq_dict,
    get_chapter_concepts_dict,
)
from .mastery import UserState

@dataclass
class Recommendation:
    chapter_id: str
    title: str
    score: float
    reasons: List[str]

class Recommender:
    def __init__(
        self,
        chapters_df: pd.DataFrame,
        prereqs_df: pd.DataFrame,
        chapter_concepts_df: pd.DataFrame,
        embedder: ChapterEmbedder,
    ):
        self.chapters = chapters_df
        self.prereq_map = get_prereq_dict(prereqs_df)
        self.chapter_concepts_map = get_chapter_concepts_dict(chapter_concepts_df)

        # 预先训练 embedding
        chapter_ids = chapters_df["chapter_id"].tolist()
        texts = self._build_embedding_documents(chapters_df)
        embedder.fit(chapter_ids, texts)
        self.embedder = embedder

        # 方便查 title
        self.id2title = dict(zip(chapters_df["chapter_id"], chapters_df["title"]))
        self.id2course = dict(zip(chapters_df["chapter_id"], chapters_df["course_id"]))

    def _build_embedding_documents(self, chapters_df: pd.DataFrame) -> List[str]:
        """Build richer training documents from available chapter metadata."""
        documents: List[str] = []
        for _, row in chapters_df.iterrows():
            parts = [str(row.get("title", ""))]
            keywords = row.get("keywords", "")
            if pd.notna(keywords) and str(keywords).strip():
                parts.append(str(keywords).replace(",", " "))
            parts.append(str(row.get("text", "")))
            documents.append(" ".join(part for part in parts if part).strip())
        return documents


    def _all_prereqs_satisfied(self, chapter_id: str, completed: set) -> bool:
        reqs = self.prereq_map.get(chapter_id, set())
        return reqs.issubset(completed)

    def _content_scores_from_profile(self, user_state: UserState) -> Dict[str, float]:
        """
        Compute similarity between all chapters and the user's history profile.
        Profile = average embedding of completed chapters.
        If history is empty, return 0s (or random/default).
        """
        if not user_state.completed_chapters:
            # Cold start: no history, return 0 similarity for all
            return {cid: 0.0 for cid in self.chapters["chapter_id"]}

        # 1. Get texts of completed chapters
        completed_ids = list(user_state.completed_chapters)
        # Filter out any that might not be in our chapters_df (data consistency)
        valid_ids = [cid for cid in completed_ids if cid in self.id2title]
        
        if not valid_ids:
             return {cid: 0.0 for cid in self.chapters["chapter_id"]}

        # 2. Get embeddings for these chapters
        # Build a map from cid -> index
        cid_to_idx = {c: i for i, c in enumerate(self.embedder.chapter_ids)}
        
        indices = [cid_to_idx[cid] for cid in valid_ids if cid in cid_to_idx]
        if not indices:
            return {cid: 0.0 for cid in self.chapters["chapter_id"]}
            
        # 3. Compute profile vector (mean)
        # shape: (N_completed, Dim) -> (1, Dim)
        profile_vec = np.asarray(np.mean(self.embedder.emb_matrix[indices], axis=0)).reshape(1, -1)
        
        # 4. Compute cosine similarity to ALL chapters
        # shape: (1, Dim) x (N_all, Dim).T -> (1, N_all)
        sims = cosine_similarity(profile_vec, self.embedder.emb_matrix)[0]
        
        return dict(zip(self.embedder.chapter_ids, sims))

    def _weakness_score(self, chapter_id: str, user_state: UserState) -> float:
        concept_ids = self.chapter_concepts_map.get(chapter_id, set())
        if not concept_ids:
            return 0.0
        user_state.ensure_concepts(concept_ids)
        # 平均“薄弱程度”：1 - mastery
        weaknesses = [1 - user_state.concept_mastery[cid] for cid in concept_ids]
        return float(np.mean(weaknesses))

    def _recent_failure_overlap(self, chapter_id: str, user_state: UserState) -> float:
        recent_failed = set(user_state.recent_failed_concepts)
        chapter_concepts = self.chapter_concepts_map.get(chapter_id, set())
        if not recent_failed or not chapter_concepts:
            return 0.0
        overlap = recent_failed & chapter_concepts
        if not overlap:
            return 0.0
        return len(overlap) / len(chapter_concepts)

    # --- 对外主接口 ---

    def recommend(
        self,
        user_state: UserState,
        k: int = 5,
        lambda_weak: float = 0.5,
        use_prereq_filter: bool = True,
        use_weakness_bonus: bool = True,
        allow_review_override: bool = True,
        use_followup_bonus: bool = True,
        use_continuity_bonus: bool = True,
        use_recent_failure_bonus: bool = True,
    ) -> List[Recommendation]:
        """
        策略：
        1) Profile-based recall: cosine(user_profile, chapter)
        2) Filter: Prereqs must be satisfied.
        3) Score = Sim + WeaknessBonus + NextChapterBonus + SameCourseBonus
        """
        
        # 1. Calculate base content scores
        content_scores = self._content_scores_from_profile(user_state)
        
        completed = set(user_state.completed_chapters)
        last_completed = user_state.last_completed_chapter
        recent_course_id = self.id2course.get(last_completed) if last_completed else None

        candidates: List[Tuple[str, float, List[str]]] = []

        for cid, sim in content_scores.items():
            
            # --- Bonus 1: Weakness ---
            # Calculate weakness FIRST to decide if we should skip "completed" check
            weak = self._weakness_score(cid, user_state)
            is_weak = weak > 0.55
            recent_failure_overlap = self._recent_failure_overlap(cid, user_state)
            is_recent_failure_match = recent_failure_overlap > 0
            is_recent_failed_chapter = (
                user_state.last_failed_chapter == cid and is_recent_failure_match
            )
            needs_review = is_weak or is_recent_failure_match
            
            # Filter: Already completed?
            # Exception: If it's a weak chapter, we allow it (Remedial / Review)
            if cid in completed and not (allow_review_override and needs_review):
                continue

            # Filter: Prereqs satisfied?
            if use_prereq_filter and not self._all_prereqs_satisfied(cid, completed):
                continue

            reasons = []
            score = sim
            
            if use_recent_failure_bonus and is_recent_failure_match:
                recent_failure_bonus = 0.25 * recent_failure_overlap
                if is_recent_failed_chapter:
                    recent_failure_bonus += 0.20
                    reasons.append("Review recent quiz errors")
                else:
                    reasons.append("Targets recent quiz errors")
                score += recent_failure_bonus

            if use_weakness_bonus and is_weak:
                score += lambda_weak * weak
                reasons.append("Review weak concepts" if cid in completed else "Strengthen weak concepts")
            
            # --- Bonus 2: Next Chapter ---
            reqs = self.prereq_map.get(cid, set())
            if use_followup_bonus:
                if last_completed and last_completed in reqs:
                    score += 0.25
                    reasons.append("Direct next chapter")
                elif reqs:
                    score += 0.05
                    reasons.append("Unlocked follow-up")
                else:
                    reasons.append("Starter chapter")
            elif not reqs:
                reasons.append("Starter chapter")
            
            # --- Bonus 3: Active Course ---
            # If the chapter belongs to the most recently active course, encourage continuity.
            course_id = self.id2course.get(cid)
            if (
                use_continuity_bonus
                and recent_course_id is not None
                and course_id == recent_course_id
                and cid != last_completed
            ):
                score += 0.15
                reasons.append("Continue current course")

            # Add basic reason
            reasons.append(f"Content match: {sim:.2f}")

            candidates.append((cid, score, reasons))

        # Sort and return
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        recs: List[Recommendation] = []
        for cid, score, r_list in candidates[:k]:
            recs.append(
                Recommendation(
                    chapter_id=cid,
                    title=self.id2title.get(cid, cid),
                    score=float(score),
                    reasons=r_list,
                )
            )
        return recs
