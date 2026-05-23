"""
HybridRecommender
=================
Combines:
  • Content-Based Filtering  — TF-IDF on genres + title tokens, cosine similarity
  • Collaborative Filtering  — SVD matrix factorisation (surprise / manual fallback)
  • Hybrid blend             — weighted combination controlled by `alpha`

Works with the MovieLens small dataset (ml-latest-small).
If the dataset is missing it downloads it automatically.
"""

import os
import zipfile
import urllib.request
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# ── Dataset URLs ──────────────────────────────────────────────────────────────
ML_URL  = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
ML_DIR   = os.path.join(DATA_DIR, "ml-latest-small")


class HybridRecommender:
    """Hybrid Movie Recommendation System."""

    def __init__(self):
        self.movies_df   = None   # enriched movies
        self.ratings_df  = None   # raw ratings
        self.cos_sim     = None   # content similarity matrix
        self.movie_idx   = None   # title → index
        self.svd_matrix  = None   # user-item matrix for collab
        self._tfidf_mat  = None
        self._vectorizer = None

    # ─────────────────────────────────────────────────────────────────────────
    # Data Loading
    # ─────────────────────────────────────────────────────────────────────────

    def load_data(self):
        """Load (and download if missing) MovieLens small dataset."""
        self._ensure_data()

        movies  = pd.read_csv(os.path.join(ML_DIR, "movies.csv"))
        ratings = pd.read_csv(os.path.join(ML_DIR, "ratings.csv"))

        # ── Enrich movies with rating stats ──────────────────────────────────
        stats = (ratings.groupby("movieId")["rating"]
                 .agg(avg_rating="mean", num_ratings="count")
                 .reset_index())
        movies = movies.merge(stats, on="movieId", how="left")
        movies["avg_rating"]  = movies["avg_rating"].fillna(0).round(2)
        movies["num_ratings"] = movies["num_ratings"].fillna(0).astype(int)

        # ── Extract year from title ───────────────────────────────────────────
        movies["year"] = (movies["title"]
                          .str.extract(r"\((\d{4})\)$")[0]
                          .fillna("N/A"))

        # ── Feature string for TF-IDF ─────────────────────────────────────────
        # genres + repeated title words (boost title signal)
        movies["features"] = (
            movies["genres"].str.replace("|", " ", regex=False) + " " +
            movies["title"].str.replace(r"[^a-zA-Z0-9 ]", " ", regex=True).str.lower()
        )

        # ── Bayesian weighted rating (better than raw avg) ────────────────────
        C = movies["avg_rating"].mean()   # global mean
        m = movies["num_ratings"].quantile(0.25)  # min votes threshold
        movies["weighted_rating"] = (
            (movies["num_ratings"] / (movies["num_ratings"] + m)) * movies["avg_rating"] +
            (m / (movies["num_ratings"] + m)) * C
        )

        self.movies_df  = movies.reset_index(drop=True)
        self.ratings_df = ratings
        self.movie_idx  = pd.Series(
            self.movies_df.index, index=self.movies_df["title"]
        )

    def _ensure_data(self):
        if os.path.exists(ML_DIR):
            return
        os.makedirs(DATA_DIR, exist_ok=True)
        zip_path = os.path.join(DATA_DIR, "ml-latest-small.zip")
        print("Downloading MovieLens dataset…")
        urllib.request.urlretrieve(ML_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(DATA_DIR)
        os.remove(zip_path)
        print("Dataset ready.")

    # ─────────────────────────────────────────────────────────────────────────
    # Content-Based Model
    # ─────────────────────────────────────────────────────────────────────────

    def build_content_model(self):
        """TF-IDF vectorisation → cosine similarity matrix."""
        tfidf = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=15_000,
            sublinear_tf=True,
        )
        self._tfidf_mat  = tfidf.fit_transform(self.movies_df["features"])
        self._vectorizer = tfidf
        self.cos_sim     = cosine_similarity(self._tfidf_mat, self._tfidf_mat)

    def _content_scores(self, movie_index: int) -> np.ndarray:
        """Return content similarity scores for all movies vs given index."""
        return self.cos_sim[movie_index].copy()

    # ─────────────────────────────────────────────────────────────────────────
    # Collaborative Filtering (SVD / matrix factorisation)
    # ─────────────────────────────────────────────────────────────────────────

    def build_collab_model(self, n_factors: int = 50):
        """Build a lightweight SVD-based item-item similarity from the user-item matrix."""
        # Build user-item pivot (sample to keep memory reasonable)
        pivot = (self.ratings_df
                 .pivot_table(index="userId", columns="movieId", values="rating")
                 .fillna(0))

        # Align with our movies list
        common_ids = [mid for mid in self.movies_df["movieId"] if mid in pivot.columns]
        pivot = pivot[common_ids]

        # SVD decomposition
        from numpy.linalg import svd
        U, S, Vt = np.linalg.svd(pivot.values, full_matrices=False)
        # Keep top n_factors
        k = min(n_factors, len(S))
        Vt_k = Vt[:k, :]  # shape (k, n_movies_in_pivot)

        # Item-item cosine similarity in latent space
        item_mat = Vt_k.T  # (n_items, k)
        norms = np.linalg.norm(item_mat, axis=1, keepdims=True)
        norms[norms == 0] = 1
        item_mat_norm = item_mat / norms
        self.svd_sim  = item_mat_norm @ item_mat_norm.T  # (n_items, n_items)
        self._collab_movie_ids = common_ids
        self._collab_idx = {mid: i for i, mid in enumerate(common_ids)}

    def _collab_scores_by_movieid(self, movie_id: int) -> dict:
        """Return collab similarity scores keyed by movieId."""
        if movie_id not in self._collab_idx:
            return {}
        idx = self._collab_idx[movie_id]
        sims = self.svd_sim[idx]
        return {mid: float(sims[i]) for i, mid in enumerate(self._collab_movie_ids)}

    def _collab_scores_from_user_ratings(self, user_ratings: dict) -> dict:
        """
        Given {title: rating}, aggregate collab scores weighted by user rating.
        """
        agg = {}
        total_w = 0.0
        for title, rating in user_ratings.items():
            if title not in self.movie_idx:
                continue
            idx   = self.movie_idx[title]
            mid   = self.movies_df.loc[idx, "movieId"]
            sims  = self._collab_scores_by_movieid(mid)
            w     = rating / 5.0
            for m2, s in sims.items():
                agg[m2] = agg.get(m2, 0.0) + s * w
            total_w += w
        if total_w > 0:
            agg = {k: v / total_w for k, v in agg.items()}
        return agg

    # ─────────────────────────────────────────────────────────────────────────
    # Hybrid Recommendation
    # ─────────────────────────────────────────────────────────────────────────

    def recommend_by_movie(
        self,
        movie_title: str,
        n: int = 10,
        alpha: float = 0.6,
        genre_filter: list = None,
        min_rating: float = 0.0,
    ) -> pd.DataFrame:
        """
        Recommend movies similar to `movie_title`.
        alpha: weight for content (0 = all collab, 1 = all content).
        """
        if movie_title not in self.movie_idx:
            return pd.DataFrame()

        idx = self.movie_idx[movie_title]
        mid = self.movies_df.loc[idx, "movieId"]

        # Content scores (all movies)
        c_scores = self._content_scores(idx)            # np array, len = all movies

        # Collab scores (subset of movies with ratings)
        col_raw = self._collab_scores_by_movieid(mid)  # {movieId: score}

        # Map collab scores onto full movie list
        col_arr = np.zeros(len(self.movies_df))
        for i, row in self.movies_df.iterrows():
            col_arr[i] = col_raw.get(row["movieId"], 0.0)

        return self._blend_and_filter(
            c_scores, col_arr, exclude_idx=idx,
            n=n, alpha=alpha,
            genre_filter=genre_filter, min_rating=min_rating,
        )

    def recommend_for_user(
        self,
        user_ratings: dict,
        n: int = 10,
        alpha: float = 0.6,
        genre_filter: list = None,
        min_rating: float = 0.0,
    ) -> pd.DataFrame:
        """
        Recommend movies based on a dict of {title: user_rating (0-5)}.
        """
        # Content: average of individual similarity vectors
        c_agg = np.zeros(len(self.movies_df))
        rated_indices = []
        total_w = 0.0
        for title, rating in user_ratings.items():
            if title not in self.movie_idx:
                continue
            i = self.movie_idx[title]
            w = rating / 5.0
            c_agg += self._content_scores(i) * w
            rated_indices.append(i)
            total_w += w
        if total_w > 0:
            c_agg /= total_w

        # Collab
        col_raw = self._collab_scores_from_user_ratings(user_ratings)
        col_arr = np.zeros(len(self.movies_df))
        for i, row in self.movies_df.iterrows():
            col_arr[i] = col_raw.get(row["movieId"], 0.0)

        return self._blend_and_filter(
            c_agg, col_arr, exclude_idx=rated_indices,
            n=n, alpha=alpha,
            genre_filter=genre_filter, min_rating=min_rating,
        )

    def _blend_and_filter(
        self, c_scores, col_scores, exclude_idx,
        n, alpha, genre_filter, min_rating
    ) -> pd.DataFrame:
        # Normalise both to [0,1]
        def norm(arr):
            mn, mx = arr.min(), arr.max()
            return (arr - mn) / (mx - mn + 1e-9)

        c_n   = norm(c_scores)
        col_n = norm(col_scores)

        hybrid = alpha * c_n + (1 - alpha) * col_n

        df = self.movies_df.copy()
        df["hybrid_score"] = hybrid

        # Exclude already-seen
        if isinstance(exclude_idx, int):
            exclude_idx = [exclude_idx]
        df = df.drop(index=exclude_idx, errors="ignore")

        # Rating filter
        df = df[df["avg_rating"] >= min_rating]

        # Genre filter
        if genre_filter:
            mask = df["genres"].apply(
                lambda g: any(gf.lower() in g.lower() for gf in genre_filter)
            )
            df = df[mask]

        # Sort
        df = df.sort_values("hybrid_score", ascending=False).head(n)
        return df.reset_index(drop=True)

    # ─────────────────────────────────────────────────────────────────────────
    # Utility helpers
    # ─────────────────────────────────────────────────────────────────────────

    def get_movie_titles(self) -> list:
        return sorted(self.movies_df["title"].tolist())

    def get_popular_movies(self, n: int = 20) -> list:
        top = (self.movies_df[self.movies_df["num_ratings"] >= 100]
               .nlargest(n, "weighted_rating")["title"]
               .tolist())
        return top

    def get_all_genres(self) -> list:
        genres = set()
        for g in self.movies_df["genres"]:
            for part in g.split("|"):
                if part.strip() and part != "(no genres listed)":
                    genres.add(part.strip())
        return sorted(genres)

    def get_genre_counts(self) -> pd.Series:
        from collections import Counter
        ctr = Counter()
        for g in self.movies_df["genres"]:
            for part in g.split("|"):
                if part.strip() and part != "(no genres listed)":
                    ctr[part.strip()] += 1
        return pd.Series(dict(sorted(ctr.items(), key=lambda x: -x[1])))

    def top_genre_in(self, results: pd.DataFrame) -> str:
        from collections import Counter
        ctr = Counter()
        for g in results["genres"]:
            for part in g.split("|"):
                if part.strip() and part != "(no genres listed)":
                    ctr[part.strip()] += 1
        return ctr.most_common(1)[0][0] if ctr else "—"
