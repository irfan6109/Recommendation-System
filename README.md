# 🎬 CineMatch: Movie Recommender System

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://recommendation-system-243bomhwgq2js4e29hpx2r.streamlit.app/)

**Live demo:** https://recommendation-system-243bomhwgq2js4e29hpx2r.streamlit.app/

A content-based movie recommender with a small Streamlit front end. Pick a movie you liked and it suggests similar ones from the TMDB 5000 dataset.

## How it works
1. Movie and credits data are merged on movie id.
2. For each movie, the plot summary, genres, keywords, top 3 cast and the director are combined into one block of text ("tags").
3. Tags are lower-cased, stemmed and turned into word-count vectors (`CountVectorizer`, top 5000 words, English stop words removed).
4. Cosine similarity between vectors decides which movies are closest.

## Features
- **Discover:** pick a movie (or hit "Surprise me") and get similar films with match percentages, genres, ratings and plot summaries
- **Browse:** most popular and top rated movies, filterable by genre
- **Sidebar controls:** number of suggestions and genre filter
- Optional real movie posters through the TMDB API

## Project structure
```
app.py             Streamlit interface (Discover, Browse and About pages)
training.py        Data preparation, vectorising and the recommend() logic
requirements.txt   Python dependencies
tmdb_5000_movies.csv
tmdb_5000_credits.csv
.streamlit/config.toml            Dark theme
```

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Movie posters (optional)
Posters come from the TMDB API. Get a free key at themoviedb.org, then create `.streamlit/secrets.toml`:
```toml
TMDB_API_KEY = "your-key-here"
```
Without a key the app still works and shows coloured placeholders. Never commit `secrets.toml` (it is already in `.gitignore`).

## Dataset
[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) from Kaggle.

This product uses the TMDB API but is not endorsed or certified by TMDB.
