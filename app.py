import os
import random
from concurrent.futures import ThreadPoolExecutor
from html import escape

import pandas as pd
import requests
import streamlit as st

from training import MovieRecommender

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")

STYLE = """
<style>
#MainMenu, footer {visibility: hidden;}
[data-testid="stHeaderActionElements"], .hero a {display: none !important;}
.block-container {padding-top: 1.5rem; max-width: 1150px;}
[data-testid="stSidebar"] {border-right: 1px solid #2a2e3d;}

.brand {text-align:center; padding:.5rem 0 1rem;}
.brand h2 {margin:0; font-size:1.7rem; background:linear-gradient(90deg,#ff4b5c,#a855f7);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;}
.brand span {color:#8b90a7; font-size:.85rem;}

.hero {text-align:center; padding:2.6rem 1rem 2.2rem; border-radius:20px; margin-bottom:1.2rem;
    background: radial-gradient(circle at 15% 20%, #ff4b5c 0%, transparent 45%),
                radial-gradient(circle at 85% 80%, #7b2ff7 0%, transparent 50%), #1b1030;}
.hero h1 {margin:0; font-size:2.9rem; color:#fff; letter-spacing:.5px;}
.hero p {margin:.5rem 0 0; color:#f3e8ff; font-size:1.1rem;}

.banner {border-radius:16px; padding:1.2rem 1.6rem; margin:1rem 0 1.2rem; color:#fff;
    background:linear-gradient(120deg,#0ea5e9,#6366f1);}
.banner.warm {background:linear-gradient(120deg,#f97316,#ef4444);}
.banner.green {background:linear-gradient(120deg,#10b981,#0ea5e9);}
.banner h3 {margin:0 0 .2rem; font-size:1.25rem;} .banner p {margin:0; opacity:.9;}

.stats {display:grid; grid-template-columns:repeat(4,1fr); gap:.8rem; margin-bottom:1.4rem;}
.stat {background:#1a1d27; border:1px solid #2a2e3d; border-radius:14px; padding:.9rem 1rem; text-align:center;}
.stat b {display:block; font-size:1.55rem; color:#ff4b5c;} .stat span {color:#9aa0b8; font-size:.82rem;}

.section {font-size:1.35rem; font-weight:700; margin:1.4rem 0 .7rem;}
.strip {display:flex; gap:.9rem; overflow-x:auto; padding-bottom:.6rem;}
.tile {flex:0 0 140px; text-align:center;}
.tile .poster {width:140px; height:200px; border-radius:12px; margin-bottom:.4rem;}
.tile b {display:block; font-size:.85rem; line-height:1.2;} .tile span {color:#ffd166; font-size:.8rem;}

.poster {display:flex; align-items:center; justify-content:center; color:#fff; font-weight:800;
    font-size:1.8rem; object-fit:cover; background-size:cover; flex-shrink:0;}
.card {display:flex; gap:1rem; background:#1a1d27; border:1px solid #2a2e3d; border-radius:14px;
    padding:.9rem; margin-bottom:1rem; min-height:170px; transition:transform .15s, border-color .15s;}
.card:hover {transform:translateY(-3px); border-color:#ff4b5c;}
.card .poster {width:100px; height:150px; border-radius:10px;}
.card h4 {margin:0; font-size:1.05rem; color:#fff;}
.rank {color:#ff4b5c; margin-right:.4rem;}
.meta {color:#9aa0b8; font-size:.8rem; margin:.15rem 0 .4rem;}
.bar {height:5px; border-radius:4px; background:#2a2e3d; margin:.35rem 0 .5rem;}
.bar > div {height:100%; border-radius:4px; background:linear-gradient(90deg,#ff4b5c,#a855f7);}
.match {color:#ffd166; font-weight:700; font-size:.85rem;}
.chip {display:inline-block; padding:.1rem .6rem; margin:0 .3rem .3rem 0; border-radius:999px;
    background:#2a2e3d; color:#cfd3e6; font-size:.72rem;}
.overview {color:#b8bccf; font-size:.85rem; line-height:1.45; margin:.3rem 0 0;}

.pick {display:flex; gap:1.2rem; background:linear-gradient(135deg,#1f2335,#2a1f3d); border-radius:16px;
    padding:1.1rem; border:1px solid #3a3f55; margin:.8rem 0 1rem;}
.pick .poster {width:120px; height:175px; border-radius:12px;}
.pick h3 {margin:0; color:#fff;} .pick em {color:#c4b5fd;}

.steps {display:grid; grid-template-columns:repeat(4,1fr); gap:.9rem; margin:1rem 0;}
.step {background:#1a1d27; border:1px solid #2a2e3d; border-radius:14px; padding:1rem;}
.step i {font-style:normal; font-size:1.8rem;} .step b {display:block; margin:.3rem 0;}
.step p {color:#9aa0b8; font-size:.85rem; margin:0;}
@media (max-width: 800px) {.stats, .steps {grid-template-columns:repeat(2,1fr);}}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


def flat(html):
    """Collapse whitespace so Markdown never reads indented HTML as a code block."""
    return " ".join(html.split())


@st.cache_resource(show_spinner="Warming up the projector...")
def get_engine():
    return MovieRecommender()


def default_key():
    """Look for a TMDB key in .streamlit/secrets.toml, then in the environment."""
    try:
        if "TMDB_API_KEY" in st.secrets:
            return st.secrets["TMDB_API_KEY"]
    except Exception:
        pass
    return os.environ.get("TMDB_API_KEY", "")


def _tmdb_get(path, key, **params):
    """Works with both kinds of TMDB credentials (v3 API key or v4 read token)."""
    headers = {"Authorization": f"Bearer {key}"} if len(key) > 40 else {}
    if len(key) <= 40:
        params["api_key"] = key
    return requests.get(f"https://api.themoviedb.org/3{path}", params=params,
                        headers=headers, timeout=6)


@st.cache_data(show_spinner=False, ttl=600)
def key_status(key):
    """'ok', 'bad' (rejected) or 'offline' (couldn't reach TMDB)."""
    if not key:
        return "none"
    try:
        return "ok" if _tmdb_get("/configuration", key).status_code == 200 else "bad"
    except Exception:
        return "offline"


@st.cache_resource
def poster_cache():
    return {}  # tmdb id -> poster url ('' means the movie has no poster)


def _fetch_poster(tmdb_id, key):
    try:
        r = _tmdb_get(f"/movie/{int(tmdb_id)}", key)
        if r.status_code == 200:
            path = r.json().get("poster_path")
            poster_cache()[tmdb_id] = f"https://image.tmdb.org/t/p/w342{path}" if path else ""
    except Exception:
        pass  # network hiccup: leave uncached so we retry next time


def warm(ids, key):
    """Download all the posters a page needs in parallel, so it loads fast."""
    if not key:
        return
    cache = poster_cache()
    missing = [i for i in set(ids) if i not in cache]
    if missing:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda i: _fetch_poster(i, key), missing))


def poster_url(tmdb_id, key):
    return poster_cache().get(tmdb_id) or None


def poster(m, key):
    url = poster_url(m["id"], key)
    if url:
        return f'<img class="poster" src="{url}" alt="">'
    hue = sum(map(ord, m["title"])) % 360          # same title -> same colour
    words = [w for w in m["title"].split() if w[0].isalnum()][:2]
    initials = escape("".join(w[0] for w in words).upper())
    bg = f"linear-gradient(135deg,hsl({hue},65%,42%),hsl({(hue + 60) % 360},70%,28%))"
    return f'<div class="poster" style="background:{bg}">{initials}</div>'


def meta_line(m):
    parts = []
    if pd.notna(m["year"]):
        parts.append(str(int(m["year"])))
    if pd.notna(m["runtime"]) and m["runtime"]:
        parts.append(f"{int(m['runtime'])} min")
    if m["vote_count"]:
        parts.append(f"⭐ {m['vote_average']:.1f}")
    return " · ".join(parts)


def chips(m):
    return "".join(f'<span class="chip">{escape(g)}</span>' for g in m["genre_list"])


def card(rank, m, key, best=None):
    score = ""
    if "score" in m and pd.notna(m["score"]):
        width = int(100 * m["score"] / best) if best else 0
        score = f'<span class="match">{m["score"]:.0%} match</span><div class="bar"><div style="width:{width}%"></div></div>'
    text = m["overview"] if len(m["overview"]) < 200 else m["overview"][:197] + "..."
    return flat(f"""<div class="card">{poster(m, key)}<div>
        <h4><span class="rank">#{rank}</span>{escape(m['title'])}</h4>
        <div class="meta">{escape(meta_line(m))}</div>{score}{chips(m)}
        <p class="overview">{escape(text)}</p></div></div>""")


def grid(df, key, with_score=False):
    warm(df["id"], key)
    best = df["score"].max() if with_score else None
    cols = st.columns(2)
    for i, (_, m) in enumerate(df.iterrows()):
        cols[i % 2].markdown(card(i + 1, m, key, best), unsafe_allow_html=True)


def banner(title, text, style=""):
    st.markdown(flat(f'<div class="banner {style}"><h3>{title}</h3><p>{text}</p></div>'),
                unsafe_allow_html=True)


engine = get_engine()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown('<div class="brand"><h2>🎬 CineMatch</h2><span>Find your next favourite film</span></div>',
                unsafe_allow_html=True)
    page = st.radio("Menu", ["🏠 Discover", "🔥 Browse", "ℹ️ About"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Settings**")
    how_many = st.slider("Suggestions", 4, 12, 6, step=2)
    genre = st.selectbox("Genre filter", ["Any"] + engine.genres())
    genre = None if genre == "Any" else genre
    secret_key = default_key()
    with st.expander("🖼️ Movie posters", expanded=not secret_key):
        if secret_key:
            tmdb_key = secret_key  # stays on the server, never put into a page widget
        else:
            tmdb_key = st.text_input("TMDB API key", type="password",
                                     help="Free at themoviedb.org. Or save it in .streamlit/secrets.toml.")
        status = key_status(tmdb_key)
        if status == "ok":
            st.success("Posters are on")
        elif status == "bad":
            st.error("TMDB rejected this key")
        elif status == "offline":
            st.warning("Couldn't reach TMDB")
    st.divider()
    s = engine.stats()
    st.caption(f"📚 {s['movies']:,} movies · {s['genres']} genres · {s['years']}")
    st.caption("This product uses the TMDB API but is not endorsed or certified by TMDB.")

# ------------------------------------------------------------------ pages
if page == "🏠 Discover":
    st.markdown(flat("""<div class="hero"><h1>Your next movie night starts here</h1>
        <p>Pick a film you loved and we'll match it with similar stories, casts and directors.</p></div>"""),
                unsafe_allow_html=True)
    st.markdown(flat(f"""<div class="stats">
        <div class="stat"><b>{s['movies']:,}</b><span>Movies</span></div>
        <div class="stat"><b>{s['genres']}</b><span>Genres</span></div>
        <div class="stat"><b>{s['avg_rating']:.1f}</b><span>Average rating</span></div>
        <div class="stat"><b>{s['years']}</b><span>Years covered</span></div></div>"""),
                unsafe_allow_html=True)

    st.markdown('<div class="section">🔥 Trending now</div>', unsafe_allow_html=True)
    trending = engine.top(8)
    warm(trending["id"], tmdb_key)
    tiles = "".join(
        f'<div class="tile">{poster(m, tmdb_key)}<b>{escape(m["title"])}</b><span>⭐ {m["vote_average"]:.1f}</span></div>'
        for _, m in trending.iterrows())
    st.markdown(flat(f'<div class="strip">{tiles}</div>'), unsafe_allow_html=True)

    banner("🎯 Find your match", "Choose a movie below, or let us surprise you.")
    if "movie" not in st.session_state:
        st.session_state.movie = "Avatar"
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    c1.selectbox("Movie you liked", engine.titles, key="movie", help="Start typing to search")
    c2.button("🎲 Surprise me", use_container_width=True,
              on_click=lambda: st.session_state.update(movie=random.choice(engine.titles)))

    chosen = st.session_state.movie
    m = engine.info(chosen)
    warm([m["id"]], tmdb_key)
    tagline = f"<em>{escape(m['tagline'])}</em>" if m["tagline"] else ""
    st.markdown(flat(f"""<div class="pick">{poster(m, tmdb_key)}<div>
        <div class="meta">YOU PICKED</div><h3>{escape(chosen)}</h3>
        <div class="meta">{escape(meta_line(m))}</div>{tagline}<br>{chips(m)}
        <p class="overview">{escape(m['overview'])}</p></div></div>"""), unsafe_allow_html=True)

    picks = engine.recommend(chosen, n=how_many, genre=genre)
    st.markdown(f'<div class="section">✨ Because you liked {escape(chosen)}</div>', unsafe_allow_html=True)
    if picks.empty:
        st.warning("Nothing matched that genre. Try another one in the sidebar.")
    else:
        grid(picks, tmdb_key, with_score=True)

elif page == "🔥 Browse":
    banner("🔥 Browse the collection", "The crowd favourites and the critics' picks. Use the sidebar to filter by genre.", "warm")
    tab1, tab2 = st.tabs(["🌟 Most popular", "🏆 Top rated"])
    with tab1:
        grid(engine.top(how_many + 4, genre, "popularity"), tmdb_key)
    with tab2:
        grid(engine.top(how_many + 4, genre, "vote_average", min_votes=1000), tmdb_key)

else:
    banner("ℹ️ How CineMatch works", "A content-based recommender, no user accounts or ratings needed.", "green")
    st.markdown(flat("""<div class="steps">
        <div class="step"><i>📥</i><b>1. Collect</b><p>Merge TMDB movie and credits data into one table.</p></div>
        <div class="step"><i>🧩</i><b>2. Combine</b><p>Blend plot, genres, keywords, top 3 cast and the director into tags.</p></div>
        <div class="step"><i>🔢</i><b>3. Vectorise</b><p>Stem the words and count them into 5,000-dimension vectors.</p></div>
        <div class="step"><i>📐</i><b>4. Compare</b><p>Cosine similarity ranks the movies closest to your pick.</p></div></div>"""),
                unsafe_allow_html=True)
    st.markdown("**Built with** Python · pandas · scikit-learn · NLTK · Streamlit")
    st.caption("Data: TMDB 5000 Movie Dataset (Kaggle). Posters come from the TMDB API. "
               "This product uses the TMDB API but is not endorsed or certified by TMDB.")
