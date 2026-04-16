# 📚 Book Recommendation System

> **Content-Based Filtering** using TF-IDF Vectorization & Cosine Similarity  
> Mini Project — Design and Analysis of Algorithms (DAA)

---

## 📌 Project Overview

This project implements a **Book Recommendation System** that suggests similar books based on their genres, descriptions, and authors. It uses **content-based filtering** — a machine-learning approach that matches book features rather than relying on user history.

| Property | Detail |
|---|---|
| Algorithm | TF-IDF + Cosine Similarity |
| Dataset | Goodreads Books Dataset (`books.csv`) |
| Libraries | Pandas, Scikit-learn, NumPy, Streamlit |
| Language | Python 3.8+ |

---

## 🗂️ Project Structure

```
book-recommender/
│
├── recommender.py      # Core engine: data loading, preprocessing, TF-IDF, similarity, recommendations
├── app.py              # Streamlit web UI (bonus)
├── requirements.txt    # Python dependencies
├── books.csv           # Dataset (download from Kaggle – see below)
└── README.md           # This file
```

---

## ⚙️ Algorithm — Step-by-Step

```
1. LOAD        →  Read books.csv into a Pandas DataFrame
2. PREPROCESS  →  Fill missing values; combine genre + description + author into 'soup'
3. VECTORIZE   →  Apply TF-IDF to convert 'soup' text into numeric feature vectors
4. SIMILARITY  →  Compute pairwise cosine similarity between all book vectors
5. RECOMMEND   →  Given a seed book, rank all other books by similarity score
6. FILTER      →  Remove books below the minimum rating threshold
7. RETURN      →  Output top-N recommendations
```

---

## 🔁 Flowchart

```
┌──────────────────────────────────────────────────────┐
│                   START                              │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│  Load books.csv  →  Pandas DataFrame                 │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│  Preprocess: fill nulls, build 'soup' feature column │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│  TF-IDF Vectorizer → Sparse matrix (books × terms)   │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│  Cosine Similarity → Square matrix (books × books)   │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│  User inputs a book title                            │
└──────────────────────┬───────────────────────────────┘
                       │
               ┌───────┴───────┐
               ▼               ▼
         Found in DB?      Not Found
               │               │
               │         Show error msg
               ▼         (suggest partial match)
┌─────────────────────────┐
│  Get similarity scores  │
│  for seed book row      │
└──────────┬──────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────┐
│  Sort books by similarity score (descending)         │
│  Apply min_rating filter                             │
│  Take top-N results                                  │
└──────────────────────────┬───────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────┐
│  Display: Title · Author · Rating · Genre · Match %  │
└──────────────────────────┬───────────────────────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │     END     │
                    └─────────────┘
```

---

## 🚀 Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/your-username/book-recommender.git
cd book-recommender
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
- Go to [Kaggle – Goodreads Books Dataset](https://www.kaggle.com/jealousleopard/goodreadsbooks)
- Download `books.csv` and place it in the project root.
- *(If `books.csv` is absent, the script automatically uses built-in sample data.)*

### 4. Run the CLI version
```bash
python recommender.py
```

### 5. Run the Streamlit UI (bonus)
```bash
streamlit run app.py
```

---

## 💻 Sample Output

```
================================================================
     📖  BOOK RECOMMENDATION SYSTEM  📖
     Content-Based Filtering with TF-IDF + Cosine Similarity
================================================================

[✓] Loaded 11127 books from 'books.csv'
[✓] Data preprocessed successfully.
[✓] TF-IDF matrix built: 11127 books × 8342 features.
[✓] Similarity matrix built: (11127, 11127)

Enter a book title to get recommendations (or 'quit' to exit):
  >> The Hunger Games

[✓] Found: 'The Hunger Games'
    Generating top-5 recommendations...

=================================================================
  📚  Top Recommendations for: "The Hunger Games"
=================================================================

  #1  Catching Fire
      Author  : Suzanne Collins
      Rating  : ★★★★☆ (4.3)
      Genre   : Young Adult Dystopia Science Fiction
      Match   : 91.2%

  #2  Mockingjay
      Author  : Suzanne Collins
      Rating  : ★★★★☆ (3.96)
      Genre   : Young Adult Dystopia Science Fiction
      Match   : 88.7%

  #3  Divergent
      Author  : Veronica Roth
      Rating  : ★★★★☆ (4.18)
      Genre   : Young Adult Dystopia Science Fiction
      Match   : 74.5%

  #4  The Maze Runner
      Author  : James Dashner
      Rating  : ★★★★☆ (4.02)
      Genre   : Young Adult Science Fiction Dystopia
      Match   : 71.3%

  #5  Insurgent
      Author  : Veronica Roth
      Rating  : ★★★★☆ (4.13)
      Genre   : Young Adult Dystopia Science Fiction
      Match   : 69.8%
=================================================================
```

---

## ✅ Advantages

| Advantage | Explanation |
|---|---|
| No user history needed | Works from day one with zero usage data |
| Transparent | Similarity scores explain *why* a book was recommended |
| Fast at query time | Similarity matrix is precomputed; lookup is O(n log n) |
| Genre + description aware | Captures both explicit tags and natural language context |
| Easy to extend | Adding new books just requires rebuilding the TF-IDF matrix |

---

## ⚠️ Limitations

| Limitation | Explanation |
|---|---|
| Cold-start for new users | Cannot personalize for a brand-new user with no history |
| Content quality matters | Poor or missing descriptions degrade recommendation quality |
| No popularity signal | A niche book with great description may outrank a popular book |
| Memory usage | Cosine similarity matrix is O(n²) — 100k books = 10 GB |
| No serendipity | Only recommends similar books; never introduces truly new genres |

---

## 🔮 Future Enhancements

### 1. Hybrid Recommendation System *(top priority)*
Combine **content-based filtering** with **collaborative filtering** (user ratings):

```
final_score = α × content_similarity + (1 − α) × collaborative_score
```

This removes cold-start problems while keeping content-awareness.

### 2. Deep Learning Embeddings
Replace TF-IDF with **BERT** or **Sentence-Transformers** to capture semantic meaning rather than just word frequency.

### 3. Real-Time Personalization
Store user click/read history and re-rank recommendations dynamically using a feedback loop.

### 4. Multilingual Support
Use multilingual embeddings to recommend books across languages.

### 5. Knowledge Graph Integration
Link books, authors, awards, and themes in a graph database (Neo4j) for richer, explainable recommendations.

---

## ❓ Viva Questions & Answers

**Q1. What is content-based filtering?**  
A: It recommends items similar to what a user has liked, based on item features (genre, description, author) rather than other users' behaviour.

**Q2. What is TF-IDF and why do we use it?**  
A: TF-IDF (Term Frequency–Inverse Document Frequency) converts text into numeric vectors. TF measures how often a word appears in a document; IDF penalises words common across all documents. It highlights distinctive words.

**Q3. What is cosine similarity?**  
A: It measures the cosine of the angle between two vectors. A score of 1 means identical; 0 means completely different. It is preferred over Euclidean distance because it is length-independent.

**Q4. What is the time complexity of building the similarity matrix?**  
A: O(n² × d), where n = number of books and d = number of TF-IDF features. Query time is O(n log n) (sorting).

**Q5. What are the limitations of cosine similarity for text?**  
A: It treats all words independently (bag-of-words), ignores word order and context, and cannot capture synonyms or semantic meaning.

**Q6. How would you handle a new book added after the model is trained?**  
A: Recompute the TF-IDF matrix and similarity matrix, or use an approximate nearest-neighbours library (e.g., FAISS) for incremental updates.

**Q7. What is collaborative filtering and how does it differ from content-based?**  
A: Collaborative filtering recommends based on what *similar users* liked. Content-based recommends based on *item attributes*. Collaborative requires user history; content-based does not.

**Q8. What is a hybrid recommendation system?**  
A: A system that combines both content-based and collaborative filtering to get the best of both — personalization *and* content awareness.

**Q9. Why do we use `stop_words="english"` in TfidfVectorizer?**  
A: Stop words (e.g., "the", "is", "and") appear in every document and add no discriminating power. Removing them reduces noise and matrix size.

**Q10. How would you evaluate the quality of your recommendations?**  
A: Offline: precision@k, recall@k, NDCG. Online: click-through rate (CTR), conversion rate, A/B testing.

---

## 📄 License

This project is submitted as an academic mini-project. Free to use and modify for educational purposes.

---

*Built with ❤️ using Python · Scikit-learn · Pandas · Streamlit*
