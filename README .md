# 🎬 AI Movie Explorer — RAG-Based Recommender System

A production-style movie recommendation engine combining **classical ML**,
**semantic vector search (FAISS)**, and **Google Gemini LLM** to recommend
movies from a 1-million-title dataset using natural language queries.

---

## 🧠 How It Works

```
User Query → Query Expansion → SentenceTransformer Embedding
    → FAISS Cosine Search (Top 50) → Re-rank (Similarity + Rating + Popularity)
        → Diversify (remove franchise dupes) → Gemini Flash Explanation → UI
```

See [`concept_explanation.md`](./concept_explanation.md) for a full plain-English walkthrough.

---

## 📂 Project Structure

```
ai-movie-explorer/
├── Moviess.ipynb              # Main notebook — full pipeline
├── recommender_logic.py       # Modular helper functions (cleaning, RAG, Gemini)
├── concept_explanation.md     # Plain-English explanation of the system
├── requirements.txt           # All Python dependencies
└── README.md                  # This file
```

---

## ⚙️ Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/ai-movie-explorer.git
cd ai-movie-explorer
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure API Keys

**Google Gemini API** (free tier at https://aistudio.google.com):
```bash
export GEMINI_API_KEY="your_gemini_key_here"
```

**Kaggle credentials** (for dataset download):
```bash
export KAGGLE_USERNAME="your_kaggle_username"
export KAGGLE_KEY="your_kaggle_api_key"
```
Or place a `kaggle.json` file at `~/.kaggle/kaggle.json`.

### 4. Run in Google Colab *(Recommended)*
- Upload `Moviess.ipynb` to [Google Colab](https://colab.research.google.com)
- Set runtime to **T4 GPU** (Runtime → Change runtime type)
- Run all cells top-to-bottom
- The Gradio UI launches automatically at the final cell

---

## 🚀 Usage Examples

Type any natural language description into the Gradio UI:

| Query | What You Get |
|---|---|
| `marvel superhero movies` | MCU-style action films, ranked by quality |
| `mind-bending psychological thrillers` | Inception-like picks |
| `romantic comedies set in New York` | Genre + setting matches |
| `highly rated 90s sci-fi` | Era + genre + quality filter |
| `movies like Interstellar` | Space, emotion, and Nolan-style narrative |

---

## 📊 ML Models Included

| Task | Model | Metrics |
|---|---|---|
| Rating prediction | XGBoost Regressor | MSE, MAE, R² |
| Genre classification | Random Forest Classifier | Accuracy |
| Sentiment analysis | DistilBERT (HuggingFace) | Positive / Negative score |

---

## 🔑 Key Technologies

| Tool | Role |
|---|---|
| `sentence-transformers` | Semantic text embeddings (MiniLM-L6-v2) |
| `faiss-cpu` | Million-scale vector similarity search |
| `google-generativeai` | Gemini Flash LLM for natural-language explanations |
| `xgboost` | Rating regression model |
| `scikit-learn` | Preprocessing + Random Forest classifier |
| `transformers` | DistilBERT sentiment analysis |
| `gradio` | Interactive web UI (Colab-ready) |
| `kagglehub` | Dataset download inside Colab |

---

## ⚠️ Notes

- First run downloads **~2 GB** of data from Kaggle — allow 5–10 minutes
- Embedding ~1M movies takes **~15–20 minutes** on a T4 GPU
- Gemini free tier has rate limits — add `time.sleep(1)` between bulk calls
- The FAISS index is built in memory — re-run indexing cells after a Colab restart

---

## 📜 License

MIT License — free to use, modify, and distribute.
