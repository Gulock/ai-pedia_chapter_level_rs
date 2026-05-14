# src/data_loader.py
import pandas as pd
from . import config

import streamlit as st

@st.cache_data
def load_all():
    courses = pd.read_csv(config.COURSES_PATH)
    chapters = pd.read_csv(config.CHAPTERS_PATH)
    concepts = pd.read_csv(config.CONCEPTS_PATH)
    chapter_concepts = pd.read_csv(config.CHAPTER_CONCEPTS_PATH)
    prereqs = pd.read_csv(config.PREREQS_PATH)
    quizzes = pd.read_csv(config.QUIZZES_PATH)
    quiz_concepts = pd.read_csv(config.QUIZ_CONCEPTS_PATH)
    return {
        "courses": courses,
        "chapters": chapters,
        "concepts": concepts,
        "chapter_concepts": chapter_concepts,
        "prereqs": prereqs,
        "quizzes": quizzes,
        "quiz_concepts": quiz_concepts,
    }

def get_prereq_dict(prereqs_df):
    """
    返回:
    - prereq_map[target] = set(所有前置 chapter_id)
    """
    prereq_map = {}
    for _, row in prereqs_df.iterrows():
        src = row["source_chapter_id"]
        tgt = row["target_chapter_id"]
        prereq_map.setdefault(tgt, set()).add(src)
    return prereq_map

def get_chapter_concepts_dict(chapter_concepts_df):
    """
    chapter_concepts_map[chapter_id] = set(concept_id)
    """
    mapping = {}
    for _, row in chapter_concepts_df.iterrows():
        cid = row["chapter_id"]
        con = row["concept_id"]
        mapping.setdefault(cid, set()).add(con)
    return mapping

def get_quiz_concepts_dict(quiz_concepts_df):
    """
    quiz_concepts_map[quiz_id] = set(concept_id)
    """
    mapping = {}
    for _, row in quiz_concepts_df.iterrows():
        qid = row["quiz_id"]
        con = row["concept_id"]
        mapping.setdefault(qid, set()).add(con)
    return mapping
