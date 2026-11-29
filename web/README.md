# Demo website

A React + TypeScript frontend and a FastAPI backend that serves the trained model.

```
web/
├── backend/    FastAPI: loads models/best_model.joblib and predicts genres
└── frontend/   React + TypeScript (Vite): the web page
```

## Before you start

Run notebooks **04 → 05** first. The backend needs:
- `models/best_model.joblib`, `models/label_encoder.joblib`, `models/all_models.joblib`
- `data/processed/test.csv`, `data/processed/movies_preprocessed.csv`

## 1. Start the backend (terminal 1)

```bash
cd web/backend
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload --port 8000
```

(Use `python -m uvicorn`, not plain `uvicorn`: with the Microsoft Store Python, the plain command isn't on PATH.)

Check it at http://127.0.0.1:8000/docs (interactive API docs).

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
| 1 Genre (classification) | notebooks 04 + 05 | genre, score per genre, key words |
| 2 Origin (classification) | notebook 07 → `models/origin_model.joblib` | origin, top 5 origins |
| 3 Similar movies (cosine similarity) | notebook 09 → `models/similarity_index.joblib` | closest plots + shared words, title search, genre/origin filters, full plot, "more like this" |

| Movie identification ("which movie is this?") | notebook 10 → `models/identify_index.joblib` + `pip install sentence-transformers` | "This is probably…" / "Is it one of these?" / "Movie not found", with poster, director, cast and other candidates |

Without notebook 10, identification falls back to exact matching (only near-copies of a dataset plot are recognized).

Tasks 2–3 are optional: if a file is missing, that card says "Model not loaded" and the rest still works.
Restart the backend after creating a new model file.

- Paste any plot → predicted genre + score for every genre
- **Random test movie**: loads a movie from the test set (never seen in training) and shows whether the prediction was correct
- **Key words**: the words in the plot that pushed the model toward its prediction (TF-IDF value × model weight)
- Sample plots for a quick demo

## Note

`backend/preprocessing.py` must stay identical to `preprocess()` in notebook 04. If you change stopwords there, change them here too.
