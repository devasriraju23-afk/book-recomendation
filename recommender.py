"""
Book Recommendation System
==========================
Uses TF-IDF vectorization and cosine similarity for content-based filtering.
Dataset: books.csv (Goodreads dataset from Kaggle)

Author  : Your Name
Date    : 2026
Subject : Design and Analysis of Algorithms – Mini Project
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


# ─────────────────────────────────────────────
# STEP 1: Load and inspect the dataset
# ─────────────────────────────────────────────
def load_data(filepath: str = "books.csv") -> pd.DataFrame:
    """
    Load the Goodreads CSV dataset into a Pandas DataFrame.
    Expected columns: title, authors, average_rating, genres, description
    """
    try:
        df = pd.read_csv(filepath)
        print(f"[✓] Loaded {len(df)} books from '{filepath}'")
        return df
    except FileNotFoundError:
        print(f"[✗] File '{filepath}' not found. Using built-in sample data instead.\n")
        return _sample_data()


# ─────────────────────────────────────────────
# STEP 2: Clean and preprocess the data
# ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean missing values and create a combined 'soup' feature
    that merges genre + description for TF-IDF vectorization.
    """
    # Fill missing text fields with empty strings
    for col in ["genres", "description", "authors"]:
        if col in df.columns:
            df[col] = df[col].fillna("")

    # Fill missing ratings with the column mean
    if "average_rating" in df.columns:
        df["average_rating"] = pd.to_numeric(df["average_rating"], errors="coerce")
        df["average_rating"] = df["average_rating"].fillna(df["average_rating"].mean())

    # Combine textual features into one 'soup' string for TF-IDF
    df["soup"] = (
        df.get("genres", "") + " "
        + df.get("description", "") + " "
        + df.get("authors", "")
    )

    # Normalize the title for case-insensitive lookups
    df["title_lower"] = df["title"].str.lower().str.strip()

    print("[✓] Data preprocessed successfully.")
    return df


# ─────────────────────────────────────────────
# STEP 3: Build the TF-IDF matrix
# ─────────────────────────────────────────────
def build_tfidf_matrix(df: pd.DataFrame):
    """
    Vectorize the 'soup' column using TF-IDF.

    TF-IDF (Term Frequency – Inverse Document Frequency):
    - TF  : How often a word appears in a book's description.
    - IDF : Penalizes words that appear in almost every book (e.g. 'the').
    Result: A numeric matrix where each row = one book's feature vector.
    """
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(df["soup"])
    print(f"[✓] TF-IDF matrix built: {tfidf_matrix.shape[0]} books × {tfidf_matrix.shape[1]} features.")
    return tfidf_matrix


# ─────────────────────────────────────────────
# STEP 4: Compute cosine similarity
# ─────────────────────────────────────────────
def build_similarity_matrix(tfidf_matrix):
    """
    Compute pairwise cosine similarity between all book vectors.

    Cosine Similarity measures the angle between two vectors:
    - Score = 1 → identical content
    - Score = 0 → completely different content
    """
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    print(f"[✓] Similarity matrix built: {similarity_matrix.shape}")
    return similarity_matrix


# ─────────────────────────────────────────────
# STEP 5: Recommend top-N books
# ─────────────────────────────────────────────
def recommend(
    book_title: str,
    df: pd.DataFrame,
    similarity_matrix,
    top_n: int = 5,
    min_rating: float = 0.0,
) -> pd.DataFrame:
    """
    Given a book title, return the top-N most similar books.

    Parameters
    ----------
    book_title       : Title of the seed book (case-insensitive).
    df               : Preprocessed DataFrame.
    similarity_matrix: Precomputed cosine similarity matrix.
    top_n            : Number of recommendations to return (default 5).
    min_rating       : Minimum average rating filter (default 0.0 = no filter).

    Returns
    -------
    A DataFrame with columns: title, authors, average_rating, genres, similarity_score
    """
    query = book_title.lower().strip()

    # Find the book in the dataset
    matches = df[df["title_lower"] == query]
    if matches.empty:
        # Try a partial match if exact match fails
        matches = df[df["title_lower"].str.contains(query, na=False)]
        if matches.empty:
            print(f"\n[✗] Book '{book_title}' not found in the dataset.")
            print("    Tip: Check the spelling or try a partial title.\n")
            return pd.DataFrame()

    # Use the first matching book
    book_index = matches.index[0]
    matched_title = df.loc[book_index, "title"]
    print(f"\n[✓] Found: '{matched_title}'")
    print(f"    Generating top-{top_n} recommendations...\n")

    # Get similarity scores for this book with every other book
    similarity_scores = list(enumerate(similarity_matrix[book_index]))

    # Sort by similarity (descending), skip index 0 (the book itself)
    similarity_scores_sorted = sorted(
        similarity_scores, key=lambda x: x[1], reverse=True
    )

    # Collect top recommendations, applying the rating filter
    recommendations = []
    for idx, score in similarity_scores_sorted:
        if idx == book_index:
            continue  # Skip the seed book itself
        row = df.iloc[idx]
        rating = row.get("average_rating", 0)
        if rating >= min_rating:
            recommendations.append(
                {
                    "title": row["title"],
                    "authors": row.get("authors", "Unknown"),
                    "average_rating": round(float(rating), 2),
                    "genres": row.get("genres", "N/A"),
                    "similarity_score": round(score, 4),
                }
            )
        if len(recommendations) == top_n:
            break

    result_df = pd.DataFrame(recommendations)
    return result_df


# ─────────────────────────────────────────────
# STEP 6: Display results nicely
# ─────────────────────────────────────────────
def display_recommendations(results: pd.DataFrame, seed_title: str) -> None:
    """Pretty-print the recommendation results."""
    if results.empty:
        return

    print("=" * 65)
    print(f"  📚  Top Recommendations for: \"{seed_title}\"")
    print("=" * 65)

    for rank, (_, row) in enumerate(results.iterrows(), start=1):
        stars = "★" * round(row["average_rating"]) + "☆" * (5 - round(row["average_rating"]))
        print(f"\n  #{rank}  {row['title']}")
        print(f"      Author  : {row['authors']}")
        print(f"      Rating  : {stars} ({row['average_rating']})")
        print(f"      Genre   : {row['genres']}")
        print(f"      Match   : {row['similarity_score'] * 100:.1f}%")

    print("\n" + "=" * 65 + "\n")


# ─────────────────────────────────────────────
# Built-in sample data (fallback if no CSV)
# ─────────────────────────────────────────────
def _sample_data() -> pd.DataFrame:
    """Return a tiny sample dataset for demonstration purposes."""
    data = {
        "title": [
            "The Hunger Games",
            "Harry Potter and the Sorcerer's Stone",
            "Catching Fire",
            "Mockingjay",
            "The Maze Runner",
            "Divergent",
            "Insurgent",
            "The Giver",
            "Ender's Game",
            "Percy Jackson and the Lightning Thief",
            "The Fellowship of the Ring",
            "The Two Towers",
            "The Return of the King",
            "A Game of Thrones",
            "Eragon",
        ],
        "authors": [
            "Suzanne Collins", "J.K. Rowling", "Suzanne Collins",
            "Suzanne Collins", "James Dashner", "Veronica Roth",
            "Veronica Roth", "Lois Lowry", "Orson Scott Card",
            "Rick Riordan", "J.R.R. Tolkien", "J.R.R. Tolkien",
            "J.R.R. Tolkien", "George R.R. Martin", "Christopher Paolini",
        ],
        "average_rating": [4.34, 4.47, 4.30, 3.96, 4.02, 4.18, 4.13, 4.13, 4.30, 4.25,
                           4.36, 4.41, 4.53, 4.44, 3.91],
        "genres": [
            "Young Adult Dystopia Science Fiction",
            "Fantasy Young Adult Magic",
            "Young Adult Dystopia Science Fiction",
            "Young Adult Dystopia Science Fiction",
            "Young Adult Science Fiction Dystopia",
            "Young Adult Dystopia Science Fiction",
            "Young Adult Dystopia Science Fiction",
            "Science Fiction Dystopia Young Adult",
            "Science Fiction Young Adult Space",
            "Fantasy Young Adult Adventure",
            "Fantasy Epic Adventure",
            "Fantasy Epic Adventure",
            "Fantasy Epic Adventure",
            "Fantasy Epic Adventure Drama",
            "Fantasy Young Adult Adventure Dragons",
        ],
        "description": [
            "In a post-apocalyptic North America, a girl fights for survival in a televised death match.",
            "A young boy discovers he is a wizard and attends Hogwarts School of Witchcraft and Wizardry.",
            "Katniss Everdeen returns to the arena for a special edition of the Hunger Games.",
            "Katniss leads a rebellion against the Capitol in the final book of the trilogy.",
            "A teen wakes up with no memory in a maze with other boys and must escape.",
            "In a future Chicago, a girl chooses a faction and uncovers a conspiracy.",
            "Tris continues fighting the faction system while questioning her allegiances.",
            "A boy in a perfect society is chosen to receive memories of the real world.",
            "A child prodigy is trained to lead Earth's armies against an alien threat.",
            "A boy discovers he is the son of Poseidon and must retrieve Zeus's lightning bolt.",
            "A hobbit joins a fellowship to destroy a powerful ring.",
            "The fellowship breaks and Frodo continues toward Mordor with Samwise.",
            "The final battle for Middle-earth decides the fate of all free peoples.",
            "Noble families compete for control of the Iron Throne in a medieval fantasy world.",
            "A farm boy discovers a dragon egg and becomes a Dragon Rider.",
        ],
    }
    df = pd.DataFrame(data)
    print(f"[✓] Loaded {len(df)} sample books.")
    return df


# ─────────────────────────────────────────────
# MAIN – entry point
# ─────────────────────────────────────────────
def main():
    print("\n" + "=" * 65)
    print("     📖  BOOK RECOMMENDATION SYSTEM  📖")
    print("     Content-Based Filtering with TF-IDF + Cosine Similarity")
    print("=" * 65 + "\n")

    # Pipeline
    df = load_data("books.csv")
    df = preprocess(df)
    tfidf_matrix = build_tfidf_matrix(df)
    similarity_matrix = build_similarity_matrix(tfidf_matrix)

    # Interactive loop
    while True:
        print("\nEnter a book title to get recommendations (or 'quit' to exit):")
        user_input = input("  >> ").strip()

        if user_input.lower() in ("quit", "exit", "q"):
            print("\nThank you for using the Book Recommender! Happy reading 📚\n")
            break

        if not user_input:
            continue

        results = recommend(
            book_title=user_input,
            df=df,
            similarity_matrix=similarity_matrix,
            top_n=5,
            min_rating=3.5,  # Only recommend books rated 3.5+
        )
        display_recommendations(results, seed_title=user_input)


if __name__ == "__main__":
    main()
