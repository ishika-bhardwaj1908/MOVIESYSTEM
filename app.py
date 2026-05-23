import streamlit as st
import pandas as pd
import numpy as np
from recommender import HybridRecommender
import time

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch – Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Background */
.stApp {
    background: linear-gradient(135deg, #0d0d1a 0%, #1a0a2e 50%, #0d1a2e 100%);
    color: #e8e0f0;
}

/* Hero title */
.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 3.8rem;
    font-weight: 900;
    background: linear-gradient(90deg, #f5c842, #ff6b9d, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -1px;
    line-height: 1.1;
    margin-bottom: 0.2rem;
}

.hero-sub {
    font-size: 1.05rem;
    color: #a09abc;
    font-weight: 300;
    letter-spacing: 0.5px;
    margin-bottom: 2rem;
}

/* Card */
.movie-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(245,200,66,0.15);
    border-radius: 16px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}
.movie-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #f5c842, #ff6b9d);
    opacity: 0;
    transition: opacity 0.3s;
}
.movie-card:hover::before { opacity: 1; }

.movie-rank {
    font-family: 'Playfair Display', serif;
    font-size: 2.5rem;
    font-weight: 900;
    color: rgba(245,200,66,0.2);
    position: absolute;
    top: 0.5rem; right: 1rem;
}

.movie-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: #f5f0ff;
    margin-bottom: 0.3rem;
}

.movie-meta {
    font-size: 0.82rem;
    color: #9b92b8;
    margin-bottom: 0.5rem;
}

.score-bar-bg {
    background: rgba(255,255,255,0.08);
    border-radius: 999px;
    height: 6px;
    margin-top: 0.5rem;
}

.score-bar-fill {
    height: 6px;
    border-radius: 999px;
    background: linear-gradient(90deg, #a78bfa, #f5c842);
}

.tag {
    display: inline-block;
    background: rgba(167,139,250,0.18);
    color: #c4b5fd;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.75rem;
    margin-right: 4px;
    margin-bottom: 4px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(13,13,26,0.95) !important;
    border-right: 1px solid rgba(167,139,250,0.1);
}

/* Inputs */
.stSelectbox > div > div, .stMultiSelect > div > div {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(167,139,250,0.3) !important;
    border-radius: 10px !important;
    color: #e8e0f0 !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #db2777) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 500 !important;
    font-size: 1rem !important;
    padding: 0.6rem 2rem !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Section header */
.section-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.5rem;
    color: #f5c842;
    margin-bottom: 1rem;
    border-left: 4px solid #f5c842;
    padding-left: 0.8rem;
}

/* Metric */
.metric-box {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(167,139,250,0.2);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.metric-val {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    color: #f5c842;
}
.metric-lbl { font-size: 0.8rem; color: #9b92b8; }

/* Divider */
hr { border-color: rgba(167,139,250,0.1) !important; }

.stSlider > div { color: #e8e0f0 !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.04);
    border-radius: 10px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #9b92b8 !important;
    border-radius: 8px !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(124,58,237,0.4) !important;
    color: #e8e0f0 !important;
}
</style>
""", unsafe_allow_html=True)


# ── Load recommender (cached) ─────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_recommender():
    rec = HybridRecommender()
    rec.load_data()
    rec.build_content_model()
    rec.build_collab_model()
    return rec


# ── Helpers ───────────────────────────────────────────────────────────────────
def stars(rating: float) -> str:
    full = int(rating / 2)
    return "★" * full + "☆" * (5 - full)


def render_card(i: int, row: pd.Series, score: float):
    genres = row.get("genres", "").replace("|", " · ")
    year   = str(row.get("year", ""))
    rating = float(row.get("avg_rating", 0))
    votes  = int(row.get("num_ratings", 0))

    tag_html = "".join(f'<span class="tag">{g.strip()}</span>'
                       for g in genres.split("·") if g.strip())

    bar_w = int(score * 100)

    st.markdown(f"""
    <div class="movie-card">
      <div class="movie-rank">#{i}</div>
      <div class="movie-title">{row['title']}</div>
      <div class="movie-meta">{year} &nbsp;|&nbsp; {stars(rating)} {rating:.1f} &nbsp;|&nbsp; {votes:,} ratings</div>
      <div>{tag_html}</div>
      <div style="margin-top:0.6rem;font-size:0.78rem;color:#9b92b8;">
          Hybrid Match Score
          <span style="float:right;color:#f5c842;font-weight:600;">{score:.0%}</span>
      </div>
      <div class="score-bar-bg">
          <div class="score-bar-fill" style="width:{bar_w}%;"></div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Hero
    st.markdown('<div class="hero-title">🎬 CineMatch</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Hybrid AI · Content-Based + Collaborative Filtering · Personalised for You</div>',
                unsafe_allow_html=True)

    with st.spinner("Loading recommendation engine…"):
        rec = load_recommender()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 🎛️ Preferences")
        st.markdown("---")

        mode = st.selectbox(
            "Recommendation Mode",
            ["Hybrid (Best)", "Content-Based Only", "Collaborative Only"],
            help="Hybrid blends both models for best results."
        )
        alpha = 0.6
        if mode == "Hybrid (Best)":
            alpha = st.slider("Content ← Blend → Collab", 0.0, 1.0, 0.6, 0.05,
                              help="0 = pure collaborative, 1 = pure content-based")

        st.markdown("---")
        n_recs = st.slider("Number of Recommendations", 5, 20, 10)

        st.markdown("---")
        st.markdown("### 🎭 Genre Filter *(optional)*")
        all_genres = sorted(rec.get_all_genres())
        genre_filter = st.multiselect("Show only these genres", all_genres)

        st.markdown("---")
        st.markdown("### ⭐ Minimum Rating")
        min_rating = st.slider("Min avg rating (out of 5)", 0.0, 5.0, 3.0, 0.1)

        st.markdown("---")
        st.markdown('<div style="font-size:0.75rem;color:#6b6080;">Built by Ishika Bhardwaj<br>B.Tech CSE · MIET Meerut<br>Python · Scikit-learn · ML</div>',
                    unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["🔍 Find by Movie", "👤 User Profile", "📊 Data Explorer"])

    # ════════════════════════════════════════════════════════════════════════
    with tab1:
        col_in, col_btn = st.columns([4, 1])
        with col_in:
            movie_titles = rec.get_movie_titles()
            selected = st.selectbox("Pick a movie you like:", movie_titles,
                                    index=movie_titles.index("Toy Story (1995)")
                                    if "Toy Story (1995)" in movie_titles else 0)
        with col_btn:
            st.markdown("<br>", unsafe_allow_html=True)
            go = st.button("✨ Recommend")

        if go or selected:
            with st.spinner("Finding your perfect matches…"):
                time.sleep(0.4)
                results = rec.recommend_by_movie(
                    movie_title=selected,
                    n=n_recs,
                    alpha=alpha if mode == "Hybrid (Best)" else (1.0 if mode == "Content-Based Only" else 0.0),
                    genre_filter=genre_filter if genre_filter else None,
                    min_rating=min_rating,
                )

            if results.empty:
                st.warning("No results found with current filters. Try relaxing genre or rating filters.")
            else:
                st.markdown(f'<div class="section-header">Because you liked: {selected}</div>',
                            unsafe_allow_html=True)

                # Stats row
                c1, c2, c3, c4 = st.columns(4)
                avg_score = results["hybrid_score"].mean()
                top_genre = rec.top_genre_in(results)
                with c1:
                    st.markdown(f'<div class="metric-box"><div class="metric-val">{len(results)}</div><div class="metric-lbl">Movies Found</div></div>', unsafe_allow_html=True)
                with c2:
                    st.markdown(f'<div class="metric-box"><div class="metric-val">{avg_score:.0%}</div><div class="metric-lbl">Avg Match Score</div></div>', unsafe_allow_html=True)
                with c3:
                    top_r = results["avg_rating"].max()
                    st.markdown(f'<div class="metric-box"><div class="metric-val">{top_r:.1f}★</div><div class="metric-lbl">Highest Rated</div></div>', unsafe_allow_html=True)
                with c4:
                    st.markdown(f'<div class="metric-box"><div class="metric-val">{top_genre}</div><div class="metric-lbl">Top Genre</div></div>', unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                for i, (_, row) in enumerate(results.iterrows(), 1):
                    render_card(i, row, row["hybrid_score"])

    # ════════════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown('<div class="section-header">Rate Movies → Get Personalised Picks</div>',
                    unsafe_allow_html=True)
        st.markdown("Rate at least **3 movies** and the AI will learn your taste profile.")

        sample_movies = rec.get_popular_movies(20)
        user_ratings  = {}

        cols = st.columns(2)
        for idx, title in enumerate(sample_movies):
            with cols[idx % 2]:
                r = st.select_slider(
                    title,
                    options=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
                    value=0.0,
                    key=f"rating_{title}",
                )
                if r > 0:
                    user_ratings[title] = r

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🎯 Get My Personalised Recommendations"):
            if len(user_ratings) < 3:
                st.warning("Please rate at least 3 movies first!")
            else:
                with st.spinner("Building your taste profile…"):
                    time.sleep(0.5)
                    results = rec.recommend_for_user(
                        user_ratings=user_ratings,
                        n=n_recs,
                        alpha=alpha if mode == "Hybrid (Best)" else (1.0 if mode == "Content-Based Only" else 0.0),
                        genre_filter=genre_filter if genre_filter else None,
                        min_rating=min_rating,
                    )

                if results.empty:
                    st.warning("No results found. Try relaxing filters.")
                else:
                    st.markdown(f'<div class="section-header">Your Personalised Picks</div>',
                                unsafe_allow_html=True)
                    for i, (_, row) in enumerate(results.iterrows(), 1):
                        render_card(i, row, row["hybrid_score"])

    # ════════════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown('<div class="section-header">Dataset Overview</div>',
                    unsafe_allow_html=True)

        df = rec.movies_df
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f'<div class="metric-box"><div class="metric-val">{len(df):,}</div><div class="metric-lbl">Total Movies</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-box"><div class="metric-val">{len(rec.ratings_df):,}</div><div class="metric-lbl">Total Ratings</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="metric-box"><div class="metric-val">{rec.ratings_df["userId"].nunique():,}</div><div class="metric-lbl">Unique Users</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Genre distribution
        st.markdown("**Genre Distribution (Top 15)**")
        genre_counts = rec.get_genre_counts().head(15)
        st.bar_chart(genre_counts)

        st.markdown("**Top Rated Movies (min 50 ratings)**")
        top_rated = (df[df["num_ratings"] >= 50]
                     .sort_values("avg_rating", ascending=False)
                     .head(10)[["title", "genres", "avg_rating", "num_ratings"]])
        st.dataframe(top_rated, use_container_width=True)


if __name__ == "__main__":
    main()
