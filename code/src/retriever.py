from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd


class Retriever:

    def __init__(self, data):

        self.data = data

        self.history = data.get(
            "message_history",
            pd.DataFrame()
        )

    def _get_text_column(self):

        for column in [
            "message_text",
            "text",
            "content",
            "body"
        ]:

            if column in self.history.columns:
                return column

        return None

    def retrieve(
        self,
        query,
        user_id=None,
        top_k=5
    ):

        if self.history.empty:
            return []

        text_column = self._get_text_column()

        if text_column is None:
            return []

        df = self.history.copy()

        # Prefer same user's history
        if (
            user_id is not None
            and "user_id" in df.columns
        ):

            user_df = df[
                df["user_id"].astype(str)
                == str(user_id)
            ]

            if not user_df.empty:
                df = user_df

        df = df.dropna(
            subset=[text_column]
        )

        if df.empty:
            return []

        texts = df[
            text_column
        ].astype(str).tolist()

        documents = [
            query
        ] + texts

        try:

            vectorizer = TfidfVectorizer(
                stop_words="english"
            )

            matrix = vectorizer.fit_transform(
                documents
            )

            scores = cosine_similarity(
                matrix[0:1],
                matrix[1:]
            )[0]

            df = df.copy()

            df["similarity"] = scores

            result = (
                df.sort_values(
                    "similarity",
                    ascending=False
                )
                .head(top_k)
            )

            return result.to_dict(
                "records"
            )

        except Exception:
            return []