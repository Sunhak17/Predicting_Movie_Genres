# Demo website

A React + TypeScript frontend and a FastAPI backend that serves the trained models.

```
web/
├── backend/
│   ├── app/
│   │   ├── main.py       FastAPI app, mounts the routers under /api/v1
│   │   ├── api/v1/       info, genre, origin, similar
│   │   ├── schemas/      request models
│   │   ├── services/     models.py (loads models via src.inference), posters.py (Wikipedia posters)
│   │   └── core/         config.py (API prefix, CORS, poster cache path)
│   ├── tests/            API tests (pytest)
│   └── requirements.txt
└── frontend/             React + TypeScript (Vite)
    └── src/
        ├── api/          backend calls + response types
        ├── components/   result cards and UI pieces
        ├── pages/        HomePage.tsx
        └── App.tsx
```

The ML logic (preprocessing, models, similarity search) lives in the project's `src/` package;
the backend only loads the saved models and exposes them over HTTP.

## Before you start

> **Developer note:** You do **not** need to download processed data, run `scripts/download_data.py`, or re-run the cleaning notebooks just to run the website. Processed datasets and trained models are already hosted on Hugging Face and are fetched automatically into Hugging Face's cache when the backend starts.

## 1. Start the backend (terminal 1)

```bash
cd web/backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8000
```

(Use `python -m uvicorn`, not plain `uvicorn`: with the Microsoft Store Python, the plain command isn't on PATH.)

Check it at http://127.0.0.1:8000/docs (interactive API docs). Tests: `python -m pytest tests` inside `web/backend`.

## 2. Start the frontend (terminal 2)

Needs Node.js 18+.

```bash
cd web/frontend
npm install
npm run dev
```

Open http://localhost:5173

## Features

| Task | Needs | Shows |
|---|---|---|
| Genre (multi-label classification) | notebook 05 (Part A, Step 8) → `models/genre/multilabel_model.joblib` | 1–3 genres, score per genre, key words |
| Origin (classification) | notebook 05 (Part B) → `models/origin/origin_model.joblib` | origin, top 5 origins |
| Similar movies (cosine similarity) | notebook 05 (Part C) → `models/similarity/similarity_index.joblib` | closest plots + shared words, title search, genre/origin filters, full plot, "more like this" |

If a model file is missing, its card says "Model not loaded" and the rest still works.
Restart the backend after creating a new model file.

- Paste any plot → 1–3 predicted genres + a score for every genre
- **Random test movie**: loads a movie from the test set (never seen in training) and shows whether the prediction was correct
- **Key words**: the words in the plot that pushed the model toward its prediction (TF-IDF value × model weight)

## Note

`preprocess()` in `src/data/preprocess.py` (used by the website) must stay identical to `preprocess()` in
notebook 04_nlp_features (used for training). If you change one (e.g. stopwords), change the other and re-run notebooks 04 → 07.
