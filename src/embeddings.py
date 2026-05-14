# src/embeddings.py
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ChapterEmbedder:
    """
    简单 TF-IDF 版，之后可以换成 SentenceTransformer：
    只要保证有 fit(corpus) 和 encode(texts) / similarity() 这些接口就行。
    """
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.chapter_ids: List[str] = []
        self.emb_matrix: np.ndarray | None = None

    def fit(self, chapter_ids: List[str], texts: List[str]):
        self.chapter_ids = chapter_ids
        self.emb_matrix = self.vectorizer.fit_transform(texts).astype(float)

    def encode(self, texts: List[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).astype(float)

    def similarity_to_all(self, text: str) -> dict:
        """
        输入一个章节文本，返回 {chapter_id: similarity}
        """
        assert self.emb_matrix is not None
        q_vec = self.encode([text])
        sims = cosine_similarity(q_vec, self.emb_matrix)[0]
        return dict(zip(self.chapter_ids, sims))
