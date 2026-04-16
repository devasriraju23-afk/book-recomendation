"""
app.py – Streamlit Web UI for the Book Recommendation System
============================================================
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
from recommender import load_data, preprocess, build_tfidf_matrix, build_similarity_matrix, recommend

# ── Page configuration ──────────────────────────────────────
st.set_page_config(
    page_title="📚 Book Recommender",
    page_icon="📚",
    layout="wide",
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.8rem;
            font-weight: 800;
            color: #2c3e50;
            text-align: center;
        }
        .subtitle {
            text-align: center;
            color: #7f8c8d;
            margin-bottom: 2rem;
        }
        .book-card {
            background: #f9f9f9;
            border-left: 5px solid #e74c3c;
            padding: 1rem 1.5rem;
            border-radius: 8px;
            margin-bottom: 1rem;
        }
        .book-title { font-size: 1.2rem; font-weight: 700; color: #2c3e50; }
        .book-meta  { color: #555; font-size: 0.9rem; }
        .score-badge {
            background: #e74c3c;
            color: white;
            padding: 2px 10px;
            border-radius: 20px;
            font-size: 0.8rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Header ───────────────────────────────────────────────────
st.markdown('<p class="main-title">📚 Book Recommendation System</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Content-Based Filtering · TF-IDF · Cosine Similarity</p>',
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Load & cache model ───────────────────────────────────────
@st.cache_resource
def load_model():
    df = load_data("books.csv")
    df = preprocess(df)
    tfidf = build_tfidf_matrix(df)
    sim   = build_similarity_matrix(tfidf)
    return df, sim

with st.spinner("Loading book database…"):
    df, similarity_matrix = load_model()

# ── Sidebar controls ─────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    top_n      = st.slider("Number of recommendations", 1, 10, 5)
    min_rating = st.slider("Minimum book rating", 0.0, 5.0, 3.5, 0.1)
    st.markdown("---")
    st.info(f"📊 Dataset: **{len(df)} books** loaded")

# ── Main input ───────────────────────────────────────────────
col1, col2 = st.columns([3, 1])
with col1:
    all_titles = sorted(df["title"].dropna().unique().tolist())
    book_title = st.selectbox(
        "🔍 Select or type a book title",
        options=[""] + all_titles,
        index=0,
    )
with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    search_btn = st.button("Get Recommendations 🚀", use_container_width=True)

# ── Results ──────────────────────────────────────────────────
if search_btn and book_title:
    results = recommend(
        book_title=book_title,
        df=df,
        similarity_matrix=similarity_matrix,
        top_n=top_n,
        min_rating=min_rating,
    )

    if results.empty:
        st.error(f"❌ Book **'{book_title}'** not found. Try a different title.")
    else:
        st.success(f"✅ Showing top {len(results)} recommendations for **'{book_title}'**")
        st.markdown("---")

        for rank, (_, row) in enumerate(results.iterrows(), start=1):
            stars = "★" * round(row["average_rating"]) + "☆" * (5 - round(row["average_rating"]))
            match_pct = f"{row['similarity_score'] * 100:.1f}%"

            st.markdown(
                f"""
                <div class="book-card">
                    <span class="book-title">#{rank} &nbsp; {row['title']}</span>
                    &nbsp;&nbsp;
                    <span class="score-badge">Match: {match_pct}</span>
                    <div class="book-meta">
                        ✍️ <b>Author:</b> {row['authors']} &nbsp;|&nbsp;
                        ⭐ <b>Rating:</b> {stars} ({row['average_rating']}) &nbsp;|&nbsp;
                        🏷️ <b>Genre:</b> {row['genres']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Download results
        csv = results.drop(columns=["similarity_score"]).to_csv(index=False)
        st.download_button(
            "⬇️ Download Recommendations as CSV",
            data=csv,
            file_name="recommendations.csv",
            mime="text/csv",
        )
elif search_btn and not book_title:
    st.warning("Please select or type a book title first.")

# ── Footer ───────────────────────────────────────────────────
st.markdown("---")
st.caption("Mini Project — Design and Analysis of Algorithms | Built with Python · Scikit-learn · Streamlit")
