"""
recommender_logic.py
====================
Core module for the AI Movie Explorer.
Handles data cleaning, document building, embedding, FAISS indexing,
retrieval, re-ranking, diversification, and Gemini LLM integration.

All functions are designed to be imported directly into the main notebook.
"""

import os
import ast
import pandas as pd
import numpy as np
import faiss
import google.generativeai as genai
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────
# SECTION 1 ─ DATA CLEANING
# ─────────────────────────────────────────────

def clean_movie_data(df: pd.DataFrame, min_vote_count: int = 1000) -> pd.DataFrame:
    """
    Filter and clean the raw movie DataFrame.

    Steps:
    - Keep only movies with enough votes (credibility threshold).
    - Remove non-movie entries (trailers, soundtracks, short films, etc.).
    - Drop rows missing title or overview (required for RAG documents).
    - Require a minimum overview length so summaries are meaningful.

    Args:
        df:              Raw movie DataFrame.
        min_vote_count:  Minimum number of votes a movie must have (default 1000).

    Returns:
        Cleaned DataFrame, reset index.
    """
    # Drop rows with too few votes — ratings on obscure films are unreliable
    df = df[df["vote_count"] > min_vote_count].copy()

    # Keywords that indicate non-film entries to exclude
    BAD_TITLE_KEYWORDS = ["making", "soundtrack", "behind", "short", "trailer",
                          "featurette", "episode"]

    def is_valid_movie(row: pd.Series) -> bool:
        title    = str(row.get("title",    "")).lower()
        overview = str(row.get("overview", "")).lower()
        genres   = str(row.get("genres_list", "")).lower()

        # Reject if title or overview contains a bad keyword
        if any(w in title    for w in BAD_TITLE_KEYWORDS): return False
        if any(w in overview for w in BAD_TITLE_KEYWORDS): return False

        # Documentaries have very different recommendation dynamics — exclude them
        if "documentary" in genres: return False

        # Overviews shorter than 80 chars give the embedder too little signal
        if len(str(row.get("overview", ""))) < 80: return False

        return True

    df = df[df.apply(is_valid_movie, axis=1)].copy()

    # Drop rows where title or overview is missing — both are required
    df = df.dropna(subset=["title", "overview"])

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# SECTION 2 ─ GENRE PARSING
# ─────────────────────────────────────────────

def parse_genres(genre_value) -> list:
    """
    Parse a genres_list cell which may be stored as a string
    representation of a Python list (e.g. "['Action', 'Drama']").

    Args:
        genre_value: A string like "['Action', 'Drama']", a real list, or None.

    Returns:
        A clean Python list of genre strings.
    """
    if isinstance(genre_value, list):
        # Already a list — just ensure all elements are strings
        return [str(g) for g in genre_value]
    if isinstance(genre_value, str):
        try:
            parsed = ast.literal_eval(genre_value)
            if isinstance(parsed, list):
                return [str(g) for g in parsed]
        except (ValueError, SyntaxError):
            pass
    return []  # Fallback: return empty list if parsing fails


# ─────────────────────────────────────────────
# SECTION 3 ─ DOCUMENT BUILDING
# ─────────────────────────────────────────────

def build_movie_doc(row: pd.Series, overview_char_limit: int = 250) -> str:
    """
    Combine a movie's metadata fields into a single text document.
    This document is what gets embedded and indexed by FAISS.

    The format is intentionally structured so the embedder can learn
    associations between genres, directors, cast, and story types.

    Args:
        row:               One row from the movie DataFrame.
        overview_char_limit: Truncate the overview to this many characters
                             to keep documents roughly equal in length.

    Returns:
        A formatted string document for embedding.
    """
    # Parse genres into a comma-separated string
    genres = parse_genres(row.get("genres_list", []))
    genres_str = ", ".join(genres) if genres else "Unknown"

    # Take only the top-3 cast members to keep the doc concise
    cast = row.get("Cast_list", [])
    if isinstance(cast, str):
        try:
            cast = ast.literal_eval(cast)
        except Exception:
            cast = []
    cast_str = " ".join([str(c) for c in cast[:3]]) if cast else "Unknown"

    director = str(row.get("Director", "Unknown"))
    overview = str(row.get("overview",  ""))[:overview_char_limit]

    return (
        f"Genres: {genres_str}. "
        f"Director: {director}. "
        f"Cast: {cast_str}. "
        f"Story: {overview}."
    )


# ─────────────────────────────────────────────
# SECTION 4 ─ EMBEDDING & FAISS INDEX
# ─────────────────────────────────────────────

def build_embeddings(text_list: list, batch_size: int = 128) -> tuple:
    """
    Embed a list of text documents using SentenceTransformer,
    then normalise them so inner-product search equals cosine similarity.

    Args:
        text_list:  List of document strings to embed.
        batch_size: Number of documents processed per GPU/CPU batch.

    Returns:
        (model, embeddings_np)
        - model:          The loaded SentenceTransformer model (reuse for queries).
        - embeddings_np:  L2-normalised float32 numpy array, shape (N, dim).
    """
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # encode() returns shape (N, 384) for MiniLM
    embeddings = model.encode(
        text_list,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    # Normalise to unit length so IndexFlatIP computes cosine similarity
    faiss.normalize_L2(embeddings)

    return model, embeddings


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build a FAISS inner-product index from pre-normalised embeddings.

    IndexFlatIP performs exact (brute-force) search.
    For >5M vectors consider IndexIVFFlat for speed.

    Args:
        embeddings: L2-normalised numpy array, shape (N, dim).

    Returns:
        Populated FAISS index ready for search.
    """
    dim   = embeddings.shape[1]        # embedding dimension (384 for MiniLM)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)              # add all movie vectors to the index
    print(f"✅ FAISS index built — {index.ntotal:,} vectors indexed.")
    return index


# ─────────────────────────────────────────────
# SECTION 5 ─ QUERY EXPANSION
# ─────────────────────────────────────────────

def expand_query(query: str) -> str:
    """
    Optionally rewrite short or ambiguous queries into richer descriptions
    so the embedder gets more signal to work with.

    This is a lightweight rule-based expansion. For a production system
    you could replace this with an LLM-based HyDE (Hypothetical Document
    Embedding) step.

    Args:
        query: The raw user input string.

    Returns:
        An expanded query string (or the original if no rule matched).
    """
    q = query.lower()

    # Map common shorthand queries to richer descriptions
    EXPANSIONS = {
        "inception":  (
            "sci-fi psychological thriller mind bending movies "
            "like Inception Nolan style complex narrative time distortion"
        ),
        "action": "high intensity action movies explosions chase combat thriller",
        "marvel": "superhero action adventure marvel cinematic universe MCU",
        "horror": "scary horror films suspense jump scare psychological terror",
        "comedy": "funny comedy light-hearted humor laughs feel-good movie",
    }

    for keyword, expanded in EXPANSIONS.items():
        if keyword in q:
            return expanded

    return query  # No rule matched — use query as-is


# ─────────────────────────────────────────────
# SECTION 6 ─ RETRIEVAL & RE-RANKING
# ─────────────────────────────────────────────

def retrieve_movies(
    query:    str,
    embedder: SentenceTransformer,
    index:    faiss.IndexFlatIP,
    m_df:     pd.DataFrame,
    k:        int = 10,
    fetch_k:  int = 50,
) -> list[dict]:
    """
    Convert the query to a vector, search FAISS for the nearest movies,
    then re-rank using a weighted blend of semantic similarity, rating,
    and popularity.

    Re-ranking weights:
        70% — semantic similarity  (how relevant is the story/genre/cast)
        20% — vote_average         (how good is the movie overall)
        10% — popularity           (mainstream appeal)

    Args:
        query:    Natural language user request.
        embedder: Loaded SentenceTransformer model (must match index).
        index:    Populated FAISS index.
        m_df:     The movie DataFrame (rows must align with FAISS vectors).
        k:        Number of final results to return.
        fetch_k:  How many FAISS candidates to fetch before re-ranking.
                  Larger fetch_k → better re-ranking, slower search.

    Returns:
        List of dicts with keys: title, final_score, rating, overview.
    """
    # Expand and embed the query
    expanded = expand_query(query)
    query_vec = embedder.encode([expanded], convert_to_numpy=True)
    faiss.normalize_L2(query_vec)   # must normalise before inner-product search

    # Retrieve top fetch_k candidates from FAISS
    scores, indices = index.search(query_vec, fetch_k)

    # Re-rank candidates using the weighted formula
    max_popularity = m_df["popularity"].max()
    results = []
    for score, idx in zip(scores[0], indices[0]):
        row = m_df.iloc[idx]
        final_score = (
            0.70 * float(score) +
            0.20 * (float(row["vote_average"]) / 10.0) +
            0.10 * (float(row["popularity"])   / max_popularity)
        )
        results.append({
            "title":       row["title"],
            "final_score": final_score,
            "rating":      row["vote_average"],
            "overview":    str(row["overview"])[:200],
        })

    # Sort by final composite score — highest first
    return sorted(results, key=lambda x: x["final_score"], reverse=True)[:k]


# ─────────────────────────────────────────────
# SECTION 7 ─ DIVERSIFICATION
# ─────────────────────────────────────────────

def diversify(results: list[dict]) -> list[dict]:
    """
    Remove franchise / sequel duplicates from the result list.

    Compares movies by the part of the title before the first colon
    (e.g. "Spider-Man: No Way Home" → key = "spider-man").
    Only the highest-scoring entry in each franchise group is kept.

    Args:
        results: Sorted list of movie dicts (highest score first).

    Returns:
        Deduplicated list preserving original sort order.
    """
    seen  = set()
    final = []
    for r in results:
        # Use everything before the first colon as the dedup key
        key = r["title"].split(":")[0].lower().strip()
        if key in seen:
            continue
        seen.add(key)
        final.append(r)
    return final


# ─────────────────────────────────────────────
# SECTION 8 ─ TOP-LEVEL RECOMMEND FUNCTION
# ─────────────────────────────────────────────

def recommend(
    query:    str,
    embedder: SentenceTransformer,
    index:    faiss.IndexFlatIP,
    m_df:     pd.DataFrame,
    k:        int = 5,
) -> list[dict]:
    """
    Full recommendation pipeline:
      expand query → retrieve → diversify → return top-k.

    Args:
        query:    Natural language user query.
        embedder: Loaded SentenceTransformer model.
        index:    Populated FAISS index.
        m_df:     Movie DataFrame (rows aligned with FAISS index).
        k:        Number of final recommendations to return.

    Returns:
        Top-k diverse movie recommendations as a list of dicts.
    """
    # Fetch 3× more than needed so diversification has enough to work with
    raw = retrieve_movies(query, embedder, index, m_df, k=k * 3)
    diverse = diversify(raw)
    return diverse[:k]


# ─────────────────────────────────────────────
# SECTION 9 ─ GEMINI LLM INTEGRATION
# ─────────────────────────────────────────────

# System instructions that steer the LLM's behaviour
SYSTEM_PROMPT = """You are an expert movie recommendation assistant.
Recommend ONLY from the movies provided in the context.
Never invent or hallucinate movies that are not in the list.
For each recommendation, explain in 2–3 sentences why it matches the user's request,
referencing the story, genre, director, or cast where relevant."""


def _format_context(movies: list[dict]) -> str:
    """Format the retrieved movies into a numbered context block for the LLM."""
    lines = []
    for i, m in enumerate(movies, 1):
        lines.append(
            f"{i}. {m['title']} | "
            f"Rating: {m['rating']}/10 | "
            f"Overview: {m['overview']}"
        )
    return "\n\n".join(lines)


def setup_gemini(api_key: str | None = None) -> str:
    """
    Configure the Gemini API and auto-detect the best available Flash model.

    Args:
        api_key: Gemini API key. If None, reads from GEMINI_API_KEY env var.

    Returns:
        The model name string to use for generation.
    """
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise ValueError("Gemini API key not found. Set GEMINI_API_KEY env var.")
    genai.configure(api_key=key)

    # Prefer Flash models (fast + cheap); fall back to any generative model
    chosen = None
    for m in genai.list_models():
        if "generateContent" in m.supported_generation_methods:
            if "flash" in m.name:
                chosen = m.name
                break
            chosen = chosen or m.name   # keep first non-flash as fallback

    print(f"🚀 Gemini model selected: {chosen}")
    return chosen


def chat_recommend(
    query:        str,
    embedder:     SentenceTransformer,
    index:        faiss.IndexFlatIP,
    m_df:         pd.DataFrame,
    model_name:   str,
    k:            int = 5,
) -> str:
    """
    End-to-end RAG pipeline: retrieve movies → build LLM prompt → generate response.

    Args:
        query:       Natural language user request.
        embedder:    Loaded SentenceTransformer model.
        index:       Populated FAISS index.
        m_df:        Movie DataFrame.
        model_name:  Gemini model name returned by setup_gemini().
        k:           Number of movies to retrieve and explain.

    Returns:
        A Markdown-formatted string with movie recommendations and explanations.
    """
    print(f"🔍 Retrieving movies for: '{query}'")
    movies = recommend(query, embedder, index, m_df, k=k)

    # Build a structured prompt: system instructions + retrieved context + user query
    context = _format_context(movies)
    prompt  = f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nUser: {query}"

    print("🤖 Sending to Gemini Flash...")
    model    = genai.GenerativeModel(model_name)
    response = model.generate_content(prompt)
    return response.text
