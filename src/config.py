# src/config.py
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"

COURSES_PATH = DATA_DIR / "courses.csv"
CHAPTERS_PATH = DATA_DIR / "chapters.csv"
CONCEPTS_PATH = DATA_DIR / "concepts.csv"
CHAPTER_CONCEPTS_PATH = DATA_DIR / "chapter_concepts.csv"
PREREQS_PATH = DATA_DIR / "prerequisites.csv"
QUIZZES_PATH = DATA_DIR / "quizzes.csv"
QUIZ_CONCEPTS_PATH = DATA_DIR / "quiz_concepts.csv"
