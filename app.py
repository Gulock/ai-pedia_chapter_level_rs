import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

# Ensure src can be imported
sys.path.append(os.path.dirname(__file__))

from src.data_loader import (
    get_chapter_concepts_dict,
    get_prereq_dict,
    get_quiz_concepts_dict,
    load_all,
)
from src.embeddings import ChapterEmbedder
from src.mastery import UserState, WEAK_MASTERY_THRESHOLD, update_mastery_from_quiz
from src.recommender import Recommender


st.set_page_config(page_title="AI-pedia Learning", layout="wide")

APP_CSS = """
<style>
    :root {
        --bg-soft: #f6f1e8;
        --panel: #fffdf8;
        --ink: #1d2a24;
        --muted: #617064;
        --accent: #0f766e;
        --accent-soft: #d9f3ef;
        --gold: #c58c2b;
        --warn: #b45309;
        --danger: #b42318;
        --line: #e6ddcf;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, #f9e7cc 0, rgba(249, 231, 204, 0) 28%),
            radial-gradient(circle at top right, #d6f0ea 0, rgba(214, 240, 234, 0) 30%),
            linear-gradient(180deg, #fcfaf5 0%, #f5efe4 100%);
    }

    .hero-card,
    .section-card,
    .chapter-card,
    .recommendation-card,
    .meta-card {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 10px 30px rgba(42, 53, 46, 0.05);
    }

    .hero-card {
        background: linear-gradient(135deg, #fffaf1 0%, #eef8f6 100%);
        border-color: #d8d8ca;
    }

    .app-kicker {
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.78rem;
        color: var(--accent);
        font-weight: 700;
        margin-bottom: 0.25rem;
    }

    .app-title {
        font-size: 2.2rem;
        line-height: 1.1;
        color: var(--ink);
        font-weight: 700;
        margin-bottom: 0.45rem;
    }

    .app-copy,
    .meta-copy {
        color: var(--muted);
        line-height: 1.6;
        font-size: 0.98rem;
    }

    .metric-label {
        color: var(--muted);
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.2rem;
    }

    .metric-value {
        color: var(--ink);
        font-size: 1.55rem;
        font-weight: 700;
        margin-bottom: 0.15rem;
    }

    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.45rem 0 0.35rem 0;
    }

    .badge {
        display: inline-block;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid transparent;
    }

    .badge-neutral {
        background: #f3eee4;
        color: #5f5444;
        border-color: #e2d6c0;
    }

    .badge-accent {
        background: var(--accent-soft);
        color: #0f5a54;
        border-color: #b9e3dc;
    }

    .badge-gold {
        background: #f9edd6;
        color: #8f6112;
        border-color: #ecd3a4;
    }

    .badge-danger {
        background: #fde7e8;
        color: var(--danger);
        border-color: #f5c5c7;
    }

    .badge-success {
        background: #e4f6ec;
        color: #166534;
        border-color: #bde4cc;
    }

    .chapter-body {
        background: rgba(255, 253, 248, 0.92);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.2rem 1.3rem;
        color: var(--ink);
        line-height: 1.8;
    }

    .course-heading {
        font-size: 1.25rem;
        color: var(--ink);
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .stMarkdown h1,
    .stMarkdown h2,
    .stMarkdown h3,
    .stMarkdown h4,
    .stMarkdown h5,
    .stMarkdown h6 {
        color: var(--ink) !important;
    }

    .stCaption,
    div[data-testid="stCaptionContainer"],
    div[data-testid="stCaptionContainer"] p {
        color: var(--muted) !important;
    }

    div[data-testid="stRadio"] div[role="radiogroup"] > label {
        background: rgba(255, 253, 248, 0.94) !important;
        border: 1px solid var(--line) !important;
        border-radius: 14px !important;
        padding: 0.5rem 0.8rem !important;
        margin-bottom: 0.45rem !important;
    }

    div[data-testid="stRadio"] div[role="radiogroup"] > label:hover {
        border-color: #d3c2a7 !important;
        background: #fffaf1 !important;
    }

    div[data-testid="stRadio"] label,
    div[data-testid="stRadio"] label p,
    div[data-testid="stRadio"] label span {
        color: var(--ink) !important;
    }

    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3,
    section[data-testid="stSidebar"] .stMarkdown h4,
    section[data-testid="stSidebar"] .stMarkdown h5,
    section[data-testid="stSidebar"] .stMarkdown h6 {
        color: #f6f1e8 !important;
        font-weight: 700 !important;
        letter-spacing: 0.01em;
        text-shadow: 0 1px 0 rgba(0, 0, 0, 0.08);
    }

    .soft-divider {
        height: 1px;
        border: none;
        background: linear-gradient(90deg, rgba(0,0,0,0), rgba(104, 95, 80, 0.24), rgba(0,0,0,0));
        margin: 1.1rem 0 0.7rem 0;
    }
</style>
"""

st.markdown(APP_CSS, unsafe_allow_html=True)


def get_concept_name_map(concepts_df: pd.DataFrame) -> dict[str, str]:
    return {
        row["concept_id"]: str(row["name"]).replace("_", " ").title()
        for _, row in concepts_df.iterrows()
    }


def init_state():
    if "data" not in st.session_state:
        st.session_state["data"] = load_all()

    if "recommender" not in st.session_state:
        data = st.session_state["data"]
        embedder = ChapterEmbedder()
        recommender = Recommender(
            chapters_df=data["chapters"],
            prereqs_df=data["prereqs"],
            chapter_concepts_df=data["chapter_concepts"],
            embedder=embedder,
        )
        st.session_state["recommender"] = recommender
        st.session_state["quiz_concepts_map"] = get_quiz_concepts_dict(data["quiz_concepts"])
        st.session_state["chapter_concepts_map"] = get_chapter_concepts_dict(data["chapter_concepts"])
        st.session_state["prereq_map"] = get_prereq_dict(data["prereqs"])
        st.session_state["concept_name_map"] = get_concept_name_map(data["concepts"])
        st.session_state["id2title"] = dict(zip(data["chapters"]["chapter_id"], data["chapters"]["title"]))
        st.session_state["id2course"] = dict(zip(data["chapters"]["chapter_id"], data["chapters"]["course_id"]))

    if "user_state" not in st.session_state:
        st.session_state["user_state"] = UserState(user_id="demo_user")

    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "home"


def get_user_state() -> UserState:
    return st.session_state["user_state"]


def get_data():
    return st.session_state["data"]


def clear_quiz_feedback_state():
    for key in list(st.session_state.keys()):
        if key.startswith("quiz_res_") or key.startswith("q_"):
            del st.session_state[key]


def reset_demo():
    st.session_state["user_state"] = UserState(user_id="demo_user")
    st.session_state["current_page"] = "home"
    st.session_state.pop("selected_chapter", None)
    clear_quiz_feedback_state()


def apply_demo_preset(preset_name: str):
    reset_demo()
    user = get_user_state()
    quiz_concepts_map = st.session_state["quiz_concepts_map"]

    if preset_name == "Linear Progress":
        user.mark_chapter_complete("C1_CH1")
        user.mark_chapter_complete("C1_CH2")
    elif preset_name == "Needs Review":
        user.mark_chapter_complete("C1_CH1")
        for _ in range(3):
            update_mastery_from_quiz(
                user,
                "Q_C1_CH1_1",
                is_correct=False,
                quiz_concepts_map=quiz_concepts_map,
                chapter_id="C1_CH1",
            )
        st.session_state["quiz_res_Q_C1_CH1_1"] = {
            "is_correct": False,
            "msg": "Loaded demo state: repeated failure on Q_C1_CH1_1.",
            "concept_labels": get_quiz_concept_labels("Q_C1_CH1_1"),
            "mastery_after": get_mastery_snapshot(get_user_state(), quiz_concepts_map.get("Q_C1_CH1_1", set())),
        }
    elif preset_name == "Cross-Course Explorer":
        for chapter_id in ("C1_CH1", "C1_CH2", "C1_CH3"):
            user.mark_chapter_complete(chapter_id)
    st.session_state["current_page"] = "home"


def mark_chapter_complete(chapter_id: str):
    get_user_state().mark_chapter_complete(chapter_id)
    st.rerun()


def get_chapter_row(chapter_id: str) -> pd.Series:
    chapters = get_data()["chapters"]
    return chapters[chapters["chapter_id"] == chapter_id].iloc[0]


def get_chapter_concept_labels(chapter_id: str) -> list[str]:
    concept_ids = st.session_state["chapter_concepts_map"].get(chapter_id, set())
    concept_name_map = st.session_state["concept_name_map"]
    return [concept_name_map.get(cid, cid) for cid in sorted(concept_ids)]


def get_quiz_concept_labels(quiz_id: str) -> list[str]:
    concept_ids = st.session_state["quiz_concepts_map"].get(quiz_id, set())
    concept_name_map = st.session_state["concept_name_map"]
    return [concept_name_map.get(cid, cid) for cid in sorted(concept_ids)]


def get_mastery_snapshot(user: UserState, concept_ids: set[str]) -> dict[str, float]:
    concept_name_map = st.session_state["concept_name_map"]
    user.ensure_concepts(concept_ids)
    return {
        concept_name_map.get(cid, cid): round(user.concept_mastery[cid], 2)
        for cid in sorted(concept_ids)
    }


def quiz_needs_recovery_practice(user: UserState, quiz_id: str) -> bool:
    concept_ids = st.session_state["quiz_concepts_map"].get(quiz_id, set())
    if not concept_ids:
        return False

    user.ensure_concepts(concept_ids)
    return any(
        cid in user.recent_failed_concepts
        and user.concept_mastery.get(cid, 0.5) < WEAK_MASTERY_THRESHOLD
        for cid in concept_ids
    )


def handle_quiz_submission(quiz_id: str, selected_option: str, correct_option: str, chapter_id: str):
    user = get_user_state()
    is_correct = selected_option == correct_option
    msg = "Correct!" if is_correct else f"Incorrect. The correct answer was {correct_option}."
    concept_ids = st.session_state["quiz_concepts_map"].get(quiz_id, set())

    update_mastery_from_quiz(
        user,
        quiz_id,
        is_correct,
        st.session_state["quiz_concepts_map"],
        chapter_id=chapter_id,
    )

    st.session_state[f"quiz_res_{quiz_id}"] = {
        "is_correct": is_correct,
        "msg": msg,
        "concept_labels": get_quiz_concept_labels(quiz_id),
        "mastery_after": get_mastery_snapshot(user, concept_ids),
    }
    st.rerun()


def is_chapter_unlocked(chapter_id: str, user: UserState) -> bool:
    prereqs = st.session_state["prereq_map"].get(chapter_id, set())
    return prereqs.issubset(user.completed_chapters)


def get_prereq_titles(chapter_id: str) -> list[str]:
    prereqs = st.session_state["prereq_map"].get(chapter_id, set())
    id2title = st.session_state["id2title"]
    return [id2title.get(cid, cid) for cid in sorted(prereqs)]


def get_current_recommendations(k: int = 4):
    return st.session_state["recommender"].recommend(get_user_state(), k=k)


def average_mastery(user: UserState) -> float:
    return float(np.mean(list(user.concept_mastery.values()))) if user.concept_mastery else 0.5


def weak_concept_labels(user: UserState, threshold: float = WEAK_MASTERY_THRESHOLD) -> list[str]:
    concept_name_map = st.session_state["concept_name_map"]
    weak_ids = [
        cid
        for cid in user.recent_failed_concepts
        if user.concept_mastery.get(cid, 0.5) < threshold
    ]
    return [concept_name_map.get(cid, cid) for cid in sorted(weak_ids)]


def render_badges(items: list[tuple[str, str]]) -> str:
    if not items:
        return ""
    html = ['<div class="badge-row">']
    for label, tone in items:
        html.append(f'<span class="badge badge-{tone}">{label}</span>')
    html.append("</div>")
    return "".join(html)


def status_badges_for_chapter(chapter_id: str, user: UserState) -> list[tuple[str, str]]:
    if chapter_id in user.completed_chapters:
        return [("Completed", "success")]
    if is_chapter_unlocked(chapter_id, user):
        return [("Unlocked", "accent")]
    return [("Locked", "danger")]


def recommendation_reason_badges(reasons: list[str]) -> list[tuple[str, str]]:
    badges: list[tuple[str, str]] = []
    for reason in reasons:
        if "Review" in reason or "Targets recent quiz errors" in reason:
            badges.append((reason, "danger"))
        elif "Direct next chapter" in reason:
            badges.append((reason, "accent"))
        elif "Continue current course" in reason:
            badges.append((reason, "gold"))
        elif "Unlocked follow-up" in reason or "Starter chapter" in reason:
            badges.append((reason, "neutral"))
    return badges


def render_sidebar():
    st.sidebar.markdown("## Demo Controls")
    st.sidebar.caption("Use the controls below to reset or quickly jump to a presentation-ready state.")

    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("Reset Demo", use_container_width=True):
            reset_demo()
            st.rerun()
    with col2:
        if st.button("Fresh Start", use_container_width=True):
            reset_demo()
            st.rerun()

    preset = st.sidebar.selectbox(
        "Load preset state",
        ["Choose a preset", "Linear Progress", "Needs Review", "Cross-Course Explorer"],
    )
    if preset != "Choose a preset":
        if st.sidebar.button("Apply preset", use_container_width=True):
            apply_demo_preset(preset)
            st.rerun()

    user = get_user_state()
    weak_labels = weak_concept_labels(user)
    recent_failed = len(user.recent_failed_concepts)
    last_completed = user.last_completed_chapter or "None yet"

    st.sidebar.markdown("---")
    st.sidebar.markdown("## Learner Snapshot")
    st.sidebar.markdown(
        render_badges(
            [
                (f"Completed: {len(user.completed_chapters)}", "success"),
                (f"Weak concepts: {len(weak_labels)}", "danger" if weak_labels else "accent"),
                (f"Recent failures: {recent_failed}", "gold" if recent_failed else "neutral"),
            ]
        ),
        unsafe_allow_html=True,
    )
    st.sidebar.caption(f"Average mastery: {average_mastery(user):.2f}")
    st.sidebar.caption(f"Last completed chapter: {last_completed}")

    if weak_labels:
        st.sidebar.write("**Current weak concepts**")
        for label in weak_labels[:6]:
            st.sidebar.write(f"- {label}")

    st.sidebar.markdown("---")
    st.sidebar.markdown("## Recommended Next")
    recs = get_current_recommendations(k=4)
    if not recs:
        st.sidebar.info("Complete a starter chapter to unlock personalized recommendations.")
        return

    for idx, rec in enumerate(recs, start=1):
        with st.sidebar.container():
            st.sidebar.markdown(
                f"""
                <div class="recommendation-card">
                    <div class="app-kicker">Recommendation {idx}</div>
                    <div class="course-heading">{rec.title}</div>
                    <div class="meta-copy">{rec.chapter_id} · score {rec.score:.2f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            badges = recommendation_reason_badges(rec.reasons)
            if badges:
                st.sidebar.markdown(render_badges(badges), unsafe_allow_html=True)
            with st.sidebar.expander("Why this recommendation?"):
                for reason in rec.reasons:
                    st.write(f"- {reason}")
            if st.sidebar.button(f"Open {rec.chapter_id}", key=f"rec_btn_{rec.chapter_id}", use_container_width=True):
                st.session_state["current_page"] = "chapter_view"
                st.session_state["selected_chapter"] = rec.chapter_id
                st.rerun()


def render_hero():
    user = get_user_state()
    recs = get_current_recommendations(k=1)
    top_rec = recs[0] if recs else None
    weak_labels = weak_concept_labels(user)

    left, right = st.columns([1.8, 1.2], gap="large")
    with left:
        st.markdown(
            """
            <div class="hero-card">
                <div class="app-kicker">Adaptive Learning Demo</div>
                <div class="app-title">AI-pedia turns course structure and quiz feedback into next-step guidance.</div>
                <div class="app-copy">
                    This interface is designed to show how prerequisite-aware progression and mastery-aware review
                    work together inside the recommender. Read a chapter, take a quiz, and watch the guidance update
                    in real time.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        if top_rec:
            st.markdown(
                f"""
                <div class="hero-card">
                    <div class="app-kicker">Current Best Next Step</div>
                    <div class="course-heading">{top_rec.title}</div>
                    <div class="meta-copy">{top_rec.chapter_id} · recommendation score {top_rec.score:.2f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            badges = recommendation_reason_badges(top_rec.reasons)
            if badges:
                st.markdown(render_badges(badges), unsafe_allow_html=True)
            if st.button("Continue with top recommendation", key="hero_top_rec", use_container_width=True):
                st.session_state["current_page"] = "chapter_view"
                st.session_state["selected_chapter"] = top_rec.chapter_id
                st.rerun()
        elif weak_labels:
            st.info("You currently have weak concepts to review. Complete a chapter or revisit quiz feedback.")
        else:
            st.info("Start with a foundation chapter to unlock personalized recommendations.")


def render_dashboard_metrics():
    user = get_user_state()
    courses = get_data()["courses"]
    chapters = get_data()["chapters"]
    weak_labels = weak_concept_labels(user)

    total_chapters = len(chapters)
    completed = len(user.completed_chapters)
    current_course = st.session_state["id2course"].get(user.last_completed_chapter, "Not started")
    unlocked = sum(is_chapter_unlocked(cid, user) for cid in chapters["chapter_id"]) - completed

    col1, col2, col3, col4 = st.columns(4)
    metric_blocks = [
        (col1, "Completed Chapters", str(completed), f"of {total_chapters} chapters"),
        (col2, "Unlocked Next", str(max(unlocked, 0)), "available to study"),
        (col3, "Weak Concepts", str(len(weak_labels)), "currently below mastery threshold"),
        (col4, "Current Track", current_course, "most recently active course"),
    ]
    for column, label, value, helper in metric_blocks:
        with column:
            st.markdown(
                f"""
                <div class="meta-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                    <div class="meta-copy">{helper}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<hr class='soft-divider'>", unsafe_allow_html=True)
    st.markdown("### Course Progress")
    for _, course_row in courses.iterrows():
        course_id = course_row["course_id"]
        course_chapters = chapters[chapters["course_id"] == course_id]
        total = len(course_chapters)
        completed_count = sum(chapter_id in user.completed_chapters for chapter_id in course_chapters["chapter_id"])
        progress = completed_count / total if total else 0

        st.markdown(
            f"""
            <div class="section-card">
                <div class="course-heading">{course_row['title']}</div>
                <div class="meta-copy">{course_row['description']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(progress, text=f"{completed_count}/{total} chapters completed")

        chapter_cols = st.columns(3, gap="medium")
        for idx, (_, chapter_row) in enumerate(course_chapters.iterrows()):
            chapter_id = chapter_row["chapter_id"]
            with chapter_cols[idx % 3]:
                badges = status_badges_for_chapter(chapter_id, user)
                concept_labels = get_chapter_concept_labels(chapter_id)[:3]
                st.markdown(
                    f"""
                    <div class="chapter-card">
                        <div class="metric-label">{chapter_id}</div>
                        <div class="course-heading">{chapter_row['title']}</div>
                        <div class="meta-copy">{', '.join(concept_labels) if concept_labels else 'Core concepts introduced inside this chapter.'}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(render_badges(badges), unsafe_allow_html=True)
                locked = not is_chapter_unlocked(chapter_id, user)
                button_label = "Open Chapter" if not locked else "Locked"
                if st.button(button_label, key=f"open_{chapter_id}", disabled=locked, use_container_width=True):
                    st.session_state["current_page"] = "chapter_view"
                    st.session_state["selected_chapter"] = chapter_id
                    st.rerun()
        st.markdown("")


def home_page():
    st.markdown("## AI-pedia Learning Dashboard")
    render_hero()
    st.markdown("")
    render_dashboard_metrics()


def render_chapter_metadata(chapter_id: str, row: pd.Series):
    user = get_user_state()
    concept_labels = get_chapter_concept_labels(chapter_id)
    prereq_titles = get_prereq_titles(chapter_id)
    keywords = [keyword.strip() for keyword in str(row.get("keywords", "")).split(",") if keyword.strip()]
    recommendations = {rec.chapter_id: rec for rec in get_current_recommendations(k=6)}
    rec = recommendations.get(chapter_id)

    col1, col2 = st.columns([1.35, 1], gap="large")
    with col1:
        st.markdown(
            f"""
            <div class="section-card">
                <div class="app-kicker">Learning Content</div>
                <div class="course-heading">{row['title']}</div>
                <div class="meta-copy">{row['chapter_id']} · Course {row['course_id']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            render_badges(
                status_badges_for_chapter(chapter_id, user)
                + [(label, "neutral") for label in keywords[:5]]
            ),
            unsafe_allow_html=True,
        )
    with col2:
        meta_lines = []
        if prereq_titles:
            meta_lines.append(f"**Prerequisites:** {', '.join(prereq_titles)}")
        else:
            meta_lines.append("**Prerequisites:** None")
        meta_lines.append(f"**Concepts covered:** {', '.join(concept_labels) if concept_labels else 'Not mapped'}")
        if rec:
            meta_lines.append("**Why recommended:** " + "; ".join(rec.reasons))
        st.markdown(
            f"""
            <div class="meta-card">
                <div class="metric-label">Recommendation Context</div>
                <div class="meta-copy">{'<br>'.join(meta_lines)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_chapter_body(text: str):
    paragraphs = [paragraph.strip() for paragraph in text.split(". ") if paragraph.strip()]
    if not paragraphs:
        st.markdown(text)
        return

    body_parts = []
    for paragraph in paragraphs:
        cleaned = paragraph if paragraph.endswith(".") else f"{paragraph}."
        body_parts.append(f"<p>{cleaned}</p>")
    st.markdown(f"<div class='chapter-body'>{''.join(body_parts)}</div>", unsafe_allow_html=True)


def render_concept_mastery(chapter_id: str):
    user = get_user_state()
    concept_ids = st.session_state["chapter_concepts_map"].get(chapter_id, set())
    if not concept_ids:
        return

    st.markdown("### Concept Mastery Snapshot")
    concept_name_map = st.session_state["concept_name_map"]
    for cid in sorted(concept_ids):
        user.ensure_concepts({cid})
        mastery = user.concept_mastery[cid]
        st.caption(f"{concept_name_map.get(cid, cid)} · mastery {mastery:.2f}")
        st.progress(float(mastery))


def chapter_view():
    chapter_id = st.session_state.get("selected_chapter")
    if not chapter_id:
        st.error("No chapter selected.")
        if st.button("Back to Dashboard"):
            st.session_state["current_page"] = "home"
            st.rerun()
        return

    row = get_chapter_row(chapter_id)
    user = get_user_state()

    top_row_left, top_row_right = st.columns([1.4, 1], gap="large")
    with top_row_left:
        if st.button("← Back to Dashboard"):
            st.session_state["current_page"] = "home"
            st.rerun()
    with top_row_right:
        if user.last_completed_chapter and user.last_completed_chapter != chapter_id:
            st.caption(f"Most recent completed chapter: {user.last_completed_chapter}")

    render_chapter_metadata(chapter_id, row)

    st.markdown("### Chapter Reading")
    render_chapter_body(str(row["text"]))

    if chapter_id in user.completed_chapters:
        st.success("You have completed this chapter.")
    else:
        if st.button("Mark as Read", use_container_width=True):
            mark_chapter_complete(chapter_id)

    render_concept_mastery(chapter_id)

    st.markdown("<hr class='soft-divider'>", unsafe_allow_html=True)
    st.markdown("### Quiz Checkpoint")
    chapter_quizzes = get_data()["quizzes"][get_data()["quizzes"]["chapter_id"] == chapter_id]

    if chapter_quizzes.empty:
        st.write("No quizzes are currently available for this chapter.")
        return

    for idx, (_, quiz_row) in enumerate(chapter_quizzes.iterrows(), start=1):
        quiz_id = quiz_row["quiz_id"]
        result = st.session_state.get(f"quiz_res_{quiz_id}")

        st.markdown(
            f"""
            <div class="section-card">
                <div class="metric-label">Quiz Question {idx}</div>
                <div class="course-heading">{quiz_row['stem']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        concept_labels = get_quiz_concept_labels(quiz_id)
        if concept_labels:
            st.markdown(
                render_badges([(label, "neutral") for label in concept_labels]),
                unsafe_allow_html=True,
            )

        if result:
            if result["is_correct"]:
                st.success(result["msg"])
            else:
                st.error(result["msg"])
            if result.get("concept_labels"):
                st.caption("Concepts affected: " + ", ".join(result["concept_labels"]))
            mastery_lines = [
                f"{label}: {value:.2f}"
                for label, value in result.get("mastery_after", {}).items()
            ]
            if mastery_lines:
                st.caption("Updated mastery: " + " · ".join(mastery_lines))

        recovery_practice = quiz_needs_recovery_practice(user, quiz_id)
        if quiz_id in user.attempted_quizzes and not recovery_practice:
            st.info("This quiz has already been completed in the current demo session.")
            continue

        if quiz_id in user.attempted_quizzes and recovery_practice:
            st.info(
                "Review practice is still available because this quiz is linked to weak or recently failed concepts."
            )

        options = {
            "A": quiz_row["option_a"],
            "B": quiz_row["option_b"],
            "C": quiz_row["option_c"],
            "D": quiz_row["option_d"],
        }
        choice = st.radio(
            "Choose answer:",
            options.keys(),
            format_func=lambda option: f"{option}) {options[option]}",
            key=f"q_{quiz_id}",
        )
        submit_label = "Submit Review Practice" if quiz_id in user.attempted_quizzes else "Submit Answer"
        if st.button(submit_label, key=f"submit_{quiz_id}", use_container_width=True):
            handle_quiz_submission(quiz_id, choice, quiz_row["correct_option"], chapter_id)


init_state()
page = st.session_state["current_page"]

render_sidebar()
if page == "home":
    home_page()
elif page == "chapter_view":
    chapter_view()
