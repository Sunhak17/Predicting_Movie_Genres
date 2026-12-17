# Movie Plot Analyzer (CinePredict)

Predict a movie's **genres** (up to 3) from its plot. Extras: predict its **origin** and find **similar movies**.
Built on the Wikipedia Movie Plots dataset.

```
├── notebooks/                          the pipeline, step by step
│   ├── 00_setup.ipynb                  run once: install packages, check setup, download data/models
│   ├── 01_data_exploration.ipynb       raw data before cleaning: missing values, duplicates, outliers, labels
│   ├── 02_data_cleaning.ipynb          cleaning + before/after comparison
│   ├── 03_eda.ipynb                    exploratory data analysis
│   ├── 04_nlp_features.ipynb           text preprocessing + TF-IDF features
│   ├── 05_model_training.ipynb         choosing the algorithm + training: genre, origin, similar movies
│   ├── 06_model_evaluation.ipynb       every model on the test set
│   └── 07_predictions.ipynb            saved models on new plots (same code as the website)
├── src/                                code shared by notebooks and the website
│   ├── data/          loader (Drive / Hugging Face sync), preprocess (cleaning + labels), split, validation
│   ├── features/      TF-IDF
│   ├── models/        genre, origin, similarity, baseline
│   ├── training/      grid search, hybrid-weight and threshold tuning
│   ├── evaluation/    metrics, model comparison, error analysis, explainability (top words)
│   ├── inference/     loads every model for the website
│   └── utils/
├── scripts/           download_data.py, run_pipeline.py, upload_to_hf.py
├── tests/             unit + integration tests (pytest)
├── data/              raw/, interim/, processed/ (not in git)
├── models/            genre/, origin/, similarity/, vectorizers/ (not in git)
└── web/               FastAPI backend + React frontend (see web/README.md)
```

## ⚠️ Important Note for Developers (Read First)

Before running any data scripts or cleaning notebooks, please note how this project manages data:

- **You do NOT need to download or clean the processed data to run the web app, tests, or evaluation notebooks.**
  All cleaned/processed datasets (`movies_clean.csv`, `movies_preprocessed.csv`, `train.csv`, `test.csv`) and trained `.joblib` models are **already stored on Hugging Face** (`LuyVirak/cinepredict-processed-data` and `LuyVirak/cinepredict-models`) and are fetched automatically from Hugging Face's cache at runtime.
- **Do NOT re-run `02_data_cleaning.ipynb`, `04_nlp_features.ipynb`, or `scripts/run_pipeline.py` unless you have added new raw CSVs to Google Drive.**
  Cleaning and pipeline runs **automatically upload** updated processed files to the shared Hugging Face repository—coordinate with the team first so you don't accidentally overwrite shared data. (For local-only experiments, set `DATA_SOURCE=local` or pass `--no-upload` to `scripts/run_pipeline.py`.)
- **`scripts/download_data.py` downloads ONLY the raw CSVs from Google Drive** (not the processed data), because processed data lives on Hugging Face. You only need to run it if you are inspecting raw files in `01_data_exploration.ipynb` or cleaning newly added raw data in `02_data_cleaning.ipynb`.

---

## Setup

Open `notebooks/00_setup.ipynb` and **Run All** once, or from a terminal:

```bash
python -m pip install -r requirements.txt -r web/backend/requirements.txt
cd web/frontend && npm install && cd ../..
pytest tests                          # check everything works
```

*(Only if you need to inspect or re-clean raw data: run `python scripts/download_data.py` to pull raw CSVs from Google Drive.)*

## Pipeline

Data Collection (01) → Data Preparation (02–04) → Choosing Learning Algorithm + Training Model (05) → Evaluating Model (06) → Predictions (07)

| Notebook | Output |
|---|---|
| 01_data_exploration | findings only (nothing saved) |
| 02_data_cleaning | `data/interim/movies_clean.csv` |
| 03_eda | figures |
| 04_nlp_features | `data/processed/movies_preprocessed.csv` |
| 05_model_training | `data/processed/train.csv`, `test.csv`; `models/genre/`, `vectorizers/`, `origin/`, `similarity/` |
| 06_model_evaluation | test-set results (nothing saved) |
| 07_predictions | predictions for new plots (nothing saved) |

Run them by hand, or all at once with `python scripts/run_pipeline.py` (`--from 05_model_training` to start later).
You don't have to run everything: missing processed files and models are downloaded from Hugging Face.

## Shared data

Raw CSVs come from the team's Google Drive folder; processed data and models live on Hugging Face.
- `python scripts/download_data.py` downloads **only the raw CSVs** from Google Drive (pass `--include-processed` only if you specifically want local copies of processed CSVs).
- Notebooks and the backend read processed datasets directly from Hugging Face's cache automatically—no need to store processed CSVs locally.
- Cleaning notebooks (`02_data_cleaning`, `04_nlp_features`) and `scripts/run_pipeline.py` **automatically upload** updated processed data to Hugging Face when you are logged in with Write access.
- Offline / local experiments: set `DATA_SOURCE=local` to disable syncing and auto-uploads (`DRIVE_REFRESH=1` re-downloads raw CSVs).
- New raw data goes in the Drive folder. Agree with the team before re-running the pipeline so two people don't overwrite each other's uploads.

## Run the web app

See [web/README.md](web/README.md).
