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

## Setup

Open `notebooks/00_setup.ipynb` and **Run All** once: it installs every package (notebooks, website, tests), checks them, and downloads the data and models.

Or from a terminal:

```bash
python -m pip install -r requirements.txt -r web/backend/requirements.txt -r requirements-dev.txt
cd web/frontend && npm install && cd ../..
python scripts/download_data.py       # raw CSVs (Google Drive) + processed data and models (Hugging Face)
pytest tests                          # check everything works
```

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

Raw CSVs come from the team's Google Drive folder; processed data and models from Hugging Face.
- Notebooks and the backend download newer versions automatically.
- A local file newer than the Hub copy (you just re-ran a notebook) is kept, not overwritten.
- Offline: the local copy is used. `DATA_SOURCE=local` turns syncing off; `DRIVE_REFRESH=1` re-downloads raw CSVs.
- New raw data goes in the Drive folder. After re-running the pipeline, publish with `python scripts/upload_to_hf.py`.
- Agree on who runs the pipeline, so two people don't overwrite each other's uploads.

## Run the web app

See [web/README.md](web/README.md).
