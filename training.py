"""Content-based movie recommender built on the TMDB 5000 dataset.

Each movie becomes a bag of words (plot, genres, keywords, top cast, director).
Movies with similar bags (cosine similarity) are recommended together.
"""

import ast
from pathlib import Path

import pandas as pd
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).parent
TOP_CAST = 3
CORE = ["id", "title", "overview", "genres", "keywords", "cast", "crew"]
EXTRA = ["tagline", "release_date", "runtime", "vote_average", "vote_count", "popularity"]
SHOW = ["id", "title", "overview", "tagline", "year", "runtime",
        "vote_average", "vote_count", "popularity", "genre_list"]


def _parse(raw):
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []


def _names(raw, limit=None):
    entries = _parse(raw)[:limit] if limit else _parse(raw)
    return [e["name"] for e in entries]


def _director(raw):
    for member in _parse(raw):
        if member.get("job") == "Director":
            return [member["name"]]
    return []


def _squash(words):
    """'Tom Hanks' -> 'tomhanks' so a full name counts as one token."""
    return [w.replace(" ", "").lower() for w in words]


class MovieRecommender:
    def __init__(self, movies_csv="tmdb_5000_movies.csv", credits_csv="tmdb_5000_credits.csv"):
        self.stemmer = PorterStemmer()
        self.df = self._load(DATA_DIR / movies_csv, DATA_DIR / credits_csv)
        vectorizer = CountVectorizer(max_features=5000, stop_words="english")
        self.matrix = vectorizer.fit_transform(self.df["tag_text"])  # stays sparse
        self._row = pd.Series(self.df.index, index=self.df["title"])

    # ---------- data preparation ----------
    def _load(self, movies_path, credits_path):
        movies = pd.read_csv(movies_path)
        credits = pd.read_csv(credits_path).rename(columns={"movie_id": "id"})[["id", "cast", "crew"]]
        df = movies.merge(credits, on="id")[CORE + EXTRA]
        df = df.dropna(subset=CORE).drop_duplicates(subset="title").reset_index(drop=True)

        df["genre_list"] = df["genres"].apply(_names)
        df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
        df["tagline"] = df["tagline"].fillna("")
        df["tag_text"] = (
            df["overview"].str.lower().str.split()
            + df["genre_list"].apply(_squash)
            + df["keywords"].apply(lambda r: _squash(_names(r)))
            + df["cast"].apply(lambda r: _squash(_names(r, TOP_CAST)))
            + df["crew"].apply(lambda r: _squash(_director(r)))
        ).apply(lambda words: " ".join(self.stemmer.stem(w) for w in words))
        return df

    # ---------- public API ----------
    @property
    def titles(self):
        return sorted(self.df["title"].tolist())

    def genres(self):
        return sorted({g for gs in self.df["genre_list"] for g in gs})

    def stats(self):
        rated = self.df[self.df["vote_count"] > 50]
        return {
            "movies": len(self.df),
            "genres": len(self.genres()),
            "avg_rating": rated["vote_average"].mean(),
            "years": f"{int(self.df['year'].min())}–{int(self.df['year'].max())}",
        }

    def info(self, title):
        return self.df.loc[self._row[title], SHOW]

    def top(self, n=10, genre=None, by="popularity", min_votes=500):
        """Most popular or best rated movies, optionally within one genre."""
        pool = self.df[self.df["vote_count"] >= min_votes]
        if genre:
            pool = pool[pool["genre_list"].apply(lambda g: genre in g)]
        return pool.nlargest(n, by)[SHOW]

    def recommend(self, title, n=5, genre=None):
        """Return the n movies most similar to `title` as a DataFrame."""
        if title not in self._row:
            return pd.DataFrame(columns=SHOW + ["score"])

        row = self._row[title]
        scores = cosine_similarity(self.matrix[row], self.matrix).ravel()
        result = self.df.assign(score=scores).drop(index=row)
        if genre:
            result = result[result["genre_list"].apply(lambda g: genre in g)]
        return result.nlargest(n, "score")[SHOW + ["score"]]
