from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TextMatcher:
    def __init__(self, method: str = "tfidf"):
        self.method = method
        self.vectorizer = None
        self.text_db = None
        self.action_ids = None

    def build_index(self, database: dict):
        texts = []
        ids = []
        for action_id, data in database.items():
            parts = []
            if data.get("name"):
                parts.append(data["name"])
            if data.get("steps"):
                parts.extend(data["steps"])
            if data.get("feeling"):
                parts.extend(data["feeling"])
            if data.get("breathing"):
                parts.extend(data["breathing"])
            texts.append(" ".join(parts))
            ids.append(action_id)

        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 3),
            max_features=5000,
        )
        self.text_db = self.vectorizer.fit_transform(texts)
        self.action_ids = ids

    def match(self, query_text: str, top_k: int = 10) -> list:
        query_vec = self.vectorizer.transform([query_text])
        scores = cosine_similarity(query_vec, self.text_db).flatten()

        ranked = sorted(
            zip(self.action_ids, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return [
            {"action_id": aid, "text_score": float(s)}
            for aid, s in ranked[:top_k]
        ]