"""FastAPI backend for the movie plot demo.

Run from web/backend:   python -m uvicorn main:app --reload --port 8000

Task 1 genre      needs notebooks 04 + 05  (required)
Task 2 origin     needs notebook 07 -> models/origin_model.joblib      (optional)
Task 3 similar    needs notebook 09 -> models/similarity_index.joblib  (optional)
Optional tasks are disabled if their file doesn't exist yet.
"""
import json
import os
import sys
import threading
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from preprocessing import preprocess  # noqa: E402

ROOT = BACKEND_DIR.parents[1]
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "processed"

# Optional Hugging Face Hub auto-download (set env vars or edit defaults after creating your HF repos)
HF_DATASET_REPO = os.environ.get("HF_DATASET_REPO", "LuyVirak/cinepredict-processed-data").strip()
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "LuyVirak/cinepredict-models").strip()


def ensure_from_hf(local_dir: Path, filename: str, repo_id: str, repo_type: str) -> Path:
    """Use local file if present; otherwise fetch/read directly from Hugging Face Hub cache."""
    target = local_dir / filename
    if target.exists() or not repo_id:
        return target
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
    except ImportError:
        return target
    try:
        print(f"Fetching {filename} from Hugging Face ({repo_type}: {repo_id})...")
        cached = hf_hub_download(repo_id=repo_id, filename=filename, repo_type=repo_type)
        return Path(cached)
    except EntryNotFoundError:
        return target
    except Exception as exc:
        print(f"Hugging Face download skipped for {filename}: {exc}")
        return target


def load_optional(name: str) -> Any:
    path = ensure_from_hf(MODELS_DIR, name, HF_MODEL_REPO, "model")
    if path.exists():
        print(f"Loaded {name}")
        return joblib.load(path)
    print(f"Not found: {name} (run its notebook to enable this task)")
    return None


# ---------------------------------------------------------------- Task 1: genre
model: Any = load_optional("best_model.joblib")                 # Pipeline: tfidf -> clf
le: Any = load_optional("label_encoder.joblib")
all_models_path = ensure_from_hf(MODELS_DIR, "all_models.joblib", HF_MODEL_REPO, "model")
all_models: dict[str, Any] = joblib.load(all_models_path) if all_models_path.exists() else {}

tfidf: Any = None
clf: Any = None
VOCAB: np.ndarray = np.array([], dtype=str)
CLASS_NAMES: np.ndarray = np.array([], dtype=str)
MODEL_NAME: str = "Not loaded"
CV_F1: float | None = None

if model is not None and le is not None:
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    VOCAB = tfidf.get_feature_names_out()
    CLASS_NAMES = le.inverse_transform(clf.classes_)            # genre name for each model output

    if all_models:
        MODEL_NAME = max(all_models, key=lambda n: all_models[n]["cv_f1_macro"])
        CV_F1 = float(all_models[MODEL_NAME]["cv_f1_macro"])
    else:
        MODEL_NAME, CV_F1 = type(clf).__name__, None

# ---------------------------------------------------------------- Task 2: origin
origin_model: Any = load_optional("origin_model.joblib")        # Pipeline tfidf -> LogisticRegression

# ---------------------------------------------------------------- Task 3: similar movies
sim_index: dict[str, Any] | None = load_optional("similarity_index.joblib")
movies_pre_path = ensure_from_hf(DATA_DIR, "movies_preprocessed.csv", HF_DATASET_REPO, "dataset")
movies_pre: pd.DataFrame | None = pd.read_csv(movies_pre_path, low_memory=False) if movies_pre_path.exists() else None

SIM_VEC: Any = None
SIM_X: Any = None
META: pd.DataFrame = pd.DataFrame()
SIM_VOCAB: np.ndarray = np.array([], dtype=str)
TITLE_LOWER: pd.Series = pd.Series(dtype=str)
FULL_PLOTS: pd.Series | None = None
GENRE_ARR: np.ndarray = np.array([], dtype=str)
ORIGIN_ARR: np.ndarray = np.array([], dtype=str)
WIKI_URLS: list[str | None] = []
DIRECTORS: list[str | None] = []
CASTS: list[str | None] = []

if sim_index is not None:
    SIM_VEC = sim_index["vectorizer"]
    SIM_X = sim_index["matrix"].tocsr()                         # movies × words, rows L2-normalized
    META = sim_index["meta"].reset_index(drop=True)
    SIM_VOCAB = SIM_VEC.get_feature_names_out()
    TITLE_LOWER = META["title"].fillna("").astype(str).str.lower()
    # Full plots, Wikipedia links, directors, and casts (from META, or merged from Hugging Face movies_preprocessed.csv)
    raw_path = ROOT / "data" / "raw" / "wiki_movie_plots_deduped.csv"
    merged_pre: pd.DataFrame | None = None
    if movies_pre is not None and ("plot" not in META.columns or "wiki_url" not in META.columns):
        pre_cols = [c for c in ["title", "year", "origin", "plot", "director", "cast", "wiki_url"] if c in movies_pre.columns]
        dedup_pre = movies_pre.loc[:, pre_cols].drop_duplicates(subset=["title", "year", "origin"])
        merged_pre = META.loc[:, ["title", "year", "origin"]].merge(
            dedup_pre, how="left", on=["title", "year", "origin"]
        )

    if "plot" in META.columns:
        FULL_PLOTS = pd.Series(META["plot"])
    elif movies_pre is not None and len(movies_pre) == len(META):
        FULL_PLOTS = pd.Series(movies_pre["plot"])
    elif merged_pre is not None and "plot" in merged_pre.columns:
        FULL_PLOTS = pd.Series(merged_pre["plot"]).fillna(META["snippet"])
    else:
        FULL_PLOTS = None

    GENRE_ARR = META["genre"].fillna("").astype(str).to_numpy()
    ORIGIN_ARR = META["origin"].fillna("").astype(str).to_numpy()

    if "wiki_url" in META.columns:
        WIKI_URLS = [u if isinstance(u, str) and u.strip() else None for u in META["wiki_url"]]
        DIRECTORS = [
            d if isinstance(d, str) and d.strip() and d.lower() != "unknown" else None
            for d in (META["director"] if "director" in META.columns else [None] * len(META))
        ]
        CASTS = [
            c if isinstance(c, str) and c.strip() else None
            for c in (META["cast"] if "cast" in META.columns else [None] * len(META))
        ]
        print(f"Wikipedia links loaded from index for {sum(u is not None for u in WIKI_URLS):,} of {len(META):,} movies")
    elif merged_pre is not None and "wiki_url" in merged_pre.columns:
        WIKI_URLS = [u if isinstance(u, str) and u.strip() else None for u in merged_pre["wiki_url"]]
        DIRECTORS = [
            d if isinstance(d, str) and d.strip() and d.lower() != "unknown" else None
            for d in (merged_pre["director"] if "director" in merged_pre.columns else [None] * len(META))
        ]
        CASTS = [
            c if isinstance(c, str) and c.strip() else None
            for c in (merged_pre["cast"] if "cast" in merged_pre.columns else [None] * len(META))
        ]
        print(f"Wikipedia links loaded from processed data for {sum(u is not None for u in WIKI_URLS):,} of {len(META):,} movies")
    elif raw_path.exists():
        raw = pd.read_csv(
            raw_path,
            usecols=["Title", "Release Year", "Origin/Ethnicity", "Director", "Cast", "Wiki Page"],
        )
        raw = raw.drop_duplicates(subset=["Title", "Release Year", "Origin/Ethnicity"])
        merged = META.merge(
            raw,
            how="left",
            left_on=["title", "year", "origin"],
            right_on=["Title", "Release Year", "Origin/Ethnicity"],
        )
        WIKI_URLS = [u if isinstance(u, str) and u.strip() else None for u in merged["Wiki Page"]]
        DIRECTORS = [d if isinstance(d, str) and d.strip() and d.lower() != "unknown" else None for d in merged["Director"]]
        CASTS = [c if isinstance(c, str) and c.strip() else None for c in merged["Cast"]]
        print(f"Wikipedia links found for {sum(u is not None for u in WIKI_URLS):,} of {len(META):,} movies")
    else:
        WIKI_URLS = [None] * len(META)
        DIRECTORS = [None] * len(META)
        CASTS = [None] * len(META)
        print("Raw dataset not found; Wikipedia links/posters disabled for similarity index.")

# a plot this similar to a movie in the dataset is treated as that movie
MATCH_THRESHOLD = 0.9

# ---------------------------------------------------------------- movie identification (notebook 10)
ID_VEC: Any = None
ID_X: Any = None
ID_EMB: np.ndarray = np.empty((0, 0), dtype=np.float32)
ID_STARTS: np.ndarray = np.array([], dtype=np.int64)
ID_META: pd.DataFrame = pd.DataFrame()
ID_W: float = 0.5
ID_HIGH: float = 0.9
ID_LOW: float = 0.5
EMB_MODEL: Any = None

ident: dict[str, Any] | None = load_optional("identify_index.joblib")
if ident is not None:
    try:
        from sentence_transformers import SentenceTransformer   # only needed for identification

        ID_VEC, ID_X = ident["tfidf"], ident["tfidf_matrix"].tocsr()
        ID_EMB = ident["chunk_emb"].astype(np.float32)          # chunk embeddings (L2-normalized)
        ID_STARTS = ident["chunk_starts"]
        ID_META = ident["meta"].reset_index(drop=True)
        ID_W, ID_HIGH, ID_LOW = float(ident["weight"]), float(ident["high"]), float(ident["low"])
        EMB_MODEL = SentenceTransformer(ident["model_name"])
        print(f"Identification index: {len(ID_META):,} movies, w={ID_W}, high={ID_HIGH:.3f}, low={ID_LOW:.3f}")
    except ImportError:
        print("sentence-transformers not installed; falling back to exact TF-IDF matching.")
        ident = None

# unseen test movies with their original plot text, for the "random test movie" button
test_csv_path = ensure_from_hf(DATA_DIR, "test.csv", HF_DATASET_REPO, "dataset")
if test_csv_path.exists() and movies_pre is not None:
    test_df = pd.read_csv(test_csv_path, low_memory=False)
    full_df = movies_pre.loc[:, ["plot_clean", "plot"]].drop_duplicates(subset=["plot_clean"])
    examples = test_df.merge(full_df, on="plot_clean", how="inner").loc[
        :, ["title", "year", "origin", "genre", "plot"]
    ]
else:
    examples = pd.DataFrame(columns=["title", "year", "origin", "genre", "plot"])

# ---------------------------------------------------------------- helpers
app = FastAPI(title="Movie Plot Analyzer")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def require_genre_model() -> None:
    if model is None or le is None or tfidf is None or clf is None:
        raise HTTPException(
            503,
            "Genre model not loaded. Run notebooks 02 -> 04 -> 05 to generate data and models, then restart.",
        )


def genre_scores(clean: str) -> tuple[np.ndarray, str]:
    if hasattr(model, "predict_proba"):
        return model.predict_proba([clean])[0], "probability"
    # Linear SVM has no probabilities: softmax its decision values into a relative score
    d = model.decision_function([clean])[0]
    e = np.exp(d - d.max())
    return e / e.sum(), "relative score"


def key_words(clean: str, class_idx: int, n: int = 10) -> list[dict[str, Any]]:
    """Words in this plot that pushed the prediction toward the predicted genre."""
    x = tfidf.transform([clean])
    idx, vals = x.indices, x.data
    if hasattr(clf, "coef_"):
        weights = clf.coef_[class_idx][idx]
    elif hasattr(clf, "feature_log_prob_"):          # Naive Bayes
        logp = clf.feature_log_prob_[:, idx]
        weights = logp[class_idx] - logp.mean(axis=0)
    else:
        return []
    contrib = vals * weights
    order = contrib.argsort()[::-1][:n]
    return [
        {"word": str(VOCAB[idx[i]]), "weight": round(float(contrib[i]), 4)}
        for i in order
        if contrib[i] > 0
    ]


def predict_origin(clean: str, n: int = 5) -> dict[str, Any] | None:
    if origin_model is None:
        return None
    probs = origin_model.predict_proba([clean])[0]
    classes = origin_model.classes_
    order = probs.argsort()[::-1]
    return {
        "origin": str(classes[order[0]]),
        "scores": [{"origin": str(classes[i]), "score": round(float(probs[i]), 4)} for i in order[:n]],
    }


def require_index() -> None:
    if sim_index is None or SIM_X is None or SIM_VEC is None:
        raise HTTPException(503, "Similar-movie index not loaded. Run the last cell of notebook 09, then restart.")


def movie_summary(i: int) -> dict[str, Any]:
    return {
        "id": int(i),
        "title": str(META.at[i, "title"]),
        "year": int(META.at[i, "year"]),
        "origin": str(META.at[i, "origin"]),
        "genre": str(META.at[i, "genre"]),
        "wiki_url": WIKI_URLS[i],
    }


# ---- posters: main image of the movie's Wikipedia article (usually the poster)
POSTER_CACHE_PATH = BACKEND_DIR / "poster_cache.json"
try:
    POSTER_CACHE: dict[str, str | None] = json.loads(POSTER_CACHE_PATH.read_text(encoding="utf-8"))
except (OSError, ValueError):
    POSTER_CACHE = {}
_cache_lock = threading.Lock()


def fetch_poster(wiki_url: str) -> str | None:
    """Ask Wikipedia's page-summary API for the article's thumbnail. Cached in memory and on disk."""
    if wiki_url in POSTER_CACHE:
        return POSTER_CACHE[wiki_url]
    slug = urllib.parse.unquote(wiki_url.rsplit("/wiki/", 1)[-1]).split("#", 1)[0]
    if not slug:
        return None
    api = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(slug, safe="")
    req = urllib.request.Request(api, headers={"User-Agent": "MoviePlotAnalyzer-demo/1.0 (student project)"})
    try:
        with urllib.request.urlopen(req, timeout=6) as res:
            data = json.load(res)
        image = (data.get("thumbnail") or data.get("originalimage") or {}).get("source")
    except Exception:
        return None                      # network problem: don't cache, try again next time
    with _cache_lock:
        POSTER_CACHE[wiki_url] = image
        POSTER_CACHE_PATH.write_text(json.dumps(POSTER_CACHE), encoding="utf-8")
    return image


def shared_words(q_vec: Any, i: int, n: int = 6) -> list[str]:
    """Words that contribute most to the similarity: highest query weight × movie weight."""
    prod = q_vec.multiply(SIM_X[i : i + 1]).tocsr()
    if prod.nnz == 0:
        return []
    order = prod.data.argsort()[::-1][:n]
    return [str(SIM_VOCAB[prod.indices[j]]) for j in order]


def find_similar(
    q_vec: Any,
    k: int,
    genre: str | None,
    origin: str | None,
    exclude: int | None,
) -> list[dict[str, Any]]:
    sims = (SIM_X @ q_vec.T).toarray().ravel()      # cosine similarity with every movie
    sims[sims >= MATCH_THRESHOLD] = -1               # skip the matched movie itself (shown in the Movie card)
    if exclude is not None:
        sims[exclude] = -1
    if genre:
        sims[GENRE_ARR != genre] = -1
    if origin:
        sims[ORIGIN_ARR != origin] = -1

    candidates = np.flatnonzero(sims > 0)
    if len(candidates) == 0:
        return []
    k = min(k, len(candidates))
    top = candidates[np.argpartition(sims[candidates], -k)[-k:]]
    top = top[np.argsort(sims[top])[::-1]]
    return [
        {
            **movie_summary(int(i)),
            "snippet": _text(META.at[int(i), "snippet"]) or "",
            "similarity": round(float(sims[i]), 3),
            "shared_words": shared_words(q_vec, int(i)),
        }
        for i in top
    ]


# ---------------------------------------------------------------- API
class PredictRequest(BaseModel):
    plot: str = Field(min_length=1, max_length=30_000)


class SimilarRequest(BaseModel):
    plot: str | None = Field(default=None, max_length=30_000)
    movie_id: int | None = None          # search "movies like this one" instead of a plot
    k: int = Field(default=5, ge=1, le=50)
    genre: str | None = None             # only return movies of this genre
    origin: str | None = None            # only return movies of this origin


@app.get("/api/info")
def info() -> dict[str, Any]:
    require_genre_model()
    return {
        "model_name": MODEL_NAME,
        "cv_f1_macro": CV_F1,
        "genres": sorted(map(str, CLASS_NAMES.tolist())),
        "vocabulary_size": len(VOCAB),
        "test_movies": len(examples),
        "origins": sorted(map(str, origin_model.classes_)) if origin_model is not None else None,
        "all_origins": sorted(map(str, META["origin"].dropna().unique())) if sim_index is not None else None,
        "similar_index_size": int(SIM_X.shape[0]) if sim_index is not None and SIM_X is not None else None,
    }


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    require_genre_model()
    clean = preprocess(req.plot)
    n_known = tfidf.transform([clean]).nnz if clean else 0
    if n_known == 0:
        raise HTTPException(422, "None of these words are in the model's vocabulary. Try a longer English plot.")

    probs, score_type = genre_scores(clean)
    best = int(probs.argmax())
    order = probs.argsort()[::-1]
    return {
        "genre": str(CLASS_NAMES[best]),
        "score_type": score_type,
        "scores": [{"genre": str(CLASS_NAMES[i]), "score": round(float(probs[i]), 4)} for i in order],
        "key_words": key_words(clean, best),
        "known_words": int(n_known),
        "origin": predict_origin(clean),      # null if notebook 07 hasn't saved its model
    }


@app.post("/api/similar")
def similar(req: SimilarRequest) -> dict[str, Any]:
    require_index()
    if req.movie_id is not None:
        if not 0 <= req.movie_id < len(META):
            raise HTTPException(404, "Movie not found")
        q_vec, query, exclude = SIM_X[req.movie_id : req.movie_id + 1], movie_summary(req.movie_id), req.movie_id
    elif req.plot and req.plot.strip():
        q_vec, query, exclude = SIM_VEC.transform([preprocess(req.plot)]), None, None
        if q_vec.nnz == 0:
            raise HTTPException(422, "None of these words are in the index vocabulary.")
    else:
        raise HTTPException(422, "Give a plot or a movie_id.")

    return {"query": query, "results": find_similar(q_vec, req.k, req.genre, req.origin, exclude)}


def _text(v: Any) -> str | None:
    return v if isinstance(v, str) and v.strip() and v.lower() != "unknown" else None


def identify(plot: str, k: int = 5) -> dict[str, Any]:
    """Hybrid search (notebook 10): w × embedding similarity + (1 − w) × TF-IDF similarity."""
    t = (ID_X @ ID_VEC.transform([preprocess(plot)]).T).toarray().ravel()
    q = EMB_MODEL.encode([plot], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
    e = np.maximum.reduceat(ID_EMB @ q, ID_STARTS)            # best chunk per movie
    scores = ID_W * e + (1 - ID_W) * t
    if len(scores) == 0:
        return {"status": "not_found", "method": "hybrid", "candidates": []}
    k = min(k, len(scores))
    top = np.argpartition(scores, -k)[-k:]
    top = top[np.argsort(scores[top])[::-1]]
    best = float(scores[top[0]])
    status = "confident" if best >= ID_HIGH else "possible" if best >= ID_LOW else "not_found"
    candidates = [
        {
            "title": str(ID_META.at[int(i), "title"]),
            "year": int(ID_META.at[int(i), "year"]),
            "origin": str(ID_META.at[int(i), "origin"]),
            "genre": _text(ID_META.at[int(i), "genre"]),
            "director": _text(ID_META.at[int(i), "director"]),
            "cast": _text(ID_META.at[int(i), "cast"]),
            "wiki_url": _text(ID_META.at[int(i), "wiki_url"]),
            "snippet": _text(ID_META.at[int(i), "snippet"]) or "",
            "score": round(float(scores[i]), 3),
        }
        for i in top
    ]
    return {"status": status, "method": "hybrid", "candidates": candidates if status != "not_found" else []}


@app.post("/api/match")
def match(req: PredictRequest) -> dict[str, Any]:
    """Which movie is this plot? Uses the hybrid index from notebook 10, or exact TF-IDF matching as a fallback."""
    if ident is not None and EMB_MODEL is not None:
        return identify(req.plot)

    # fallback (notebook 10 not run): only near-identical plots are recognized
    require_index()
    q_vec = SIM_VEC.transform([preprocess(req.plot)])
    sims = (SIM_X @ q_vec.T).toarray().ravel() if q_vec.nnz else np.zeros(1)
    best = int(sims.argmax())
    if q_vec.nnz == 0 or sims[best] < MATCH_THRESHOLD:
        return {"status": "not_found", "method": "exact", "candidates": []}
    return {
        "status": "confident",
        "method": "exact",
        "candidates": [
            {
                **{k: v for k, v in movie_summary(best).items() if k != "id"},
                "director": DIRECTORS[best],
                "cast": CASTS[best],
                "snippet": _text(META.at[best, "snippet"]) or "",
                "score": round(float(sims[best]), 3),
            }
        ],
    }


@app.get("/api/poster")
def poster_by_wiki(wiki: str = Query(max_length=500)) -> dict[str, str | None]:
    """Poster for any movie by its Wikipedia link (used for identification results)."""
    if not wiki.startswith(("https://en.wikipedia.org/wiki/", "http://en.wikipedia.org/wiki/")):
        raise HTTPException(400, "Only English Wikipedia links are supported")
    return {"image": fetch_poster(wiki), "wiki_url": wiki}


@app.get("/api/movies/search")
def search_movies(
    q: str = Query(min_length=1, max_length=100),
    limit: int = Query(8, ge=1, le=20),
) -> list[dict[str, Any]]:
    """Title search: titles starting with the query first, then titles containing it."""
    require_index()
    q = q.strip().lower()
    if len(q) < 2:
        return []
    starts = TITLE_LOWER.str.startswith(q, na=False)
    contains = TITLE_LOWER.str.contains(q, regex=False, na=False) & ~starts
    ids = list(META.index[starts]) + list(META.index[contains])
    return [movie_summary(int(i)) for i in ids[:limit]]


@app.get("/api/movies/{movie_id}")
def get_movie(movie_id: int) -> dict[str, Any]:
    require_index()
    if not 0 <= movie_id < len(META):
        raise HTTPException(404, "Movie not found")
    plot = str(FULL_PLOTS.iat[movie_id]) if FULL_PLOTS is not None else str(META.at[movie_id, "snippet"])
    return {**movie_summary(movie_id), "plot": plot}


@app.get("/api/movies/{movie_id}/poster")
def get_poster(movie_id: int) -> dict[str, str | None]:
    require_index()
    if not 0 <= movie_id < len(META):
        raise HTTPException(404, "Movie not found")
    wiki_url = WIKI_URLS[movie_id]
    return {"image": fetch_poster(wiki_url) if wiki_url else None, "wiki_url": wiki_url}


@app.get("/api/random-example")
def random_example() -> dict[str, Any]:
    if not examples.empty:
        row = examples.sample(1).iloc[0]
        return {
            "title": str(row["title"]),
            "year": int(row["year"]),
            "origin": str(row["origin"]),
            "genre": str(row["genre"]),
            "plot": str(row["plot"]),
        }
    if sim_index is not None and not META.empty:
        row = META.sample(1).iloc[0]
        plot_txt = str(row["plot"]) if "plot" in META.columns else str(row["snippet"])
        return {
            "title": str(row["title"]),
            "year": int(row["year"]),
            "origin": str(row["origin"]),
            "genre": str(row["genre"]),
            "plot": plot_txt,
        }
    raise HTTPException(503, "Test movies not loaded. Run notebooks 02 -> 04 -> 05, then restart.")
