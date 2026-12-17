import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.utils.io import read_manifest, replace_file, write_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_INTERIM_DIR = DATA_DIR / "interim"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/15fHu-rqfOPxEoG8AMh_sUgxY3zStfT3l?usp=sharing"

HF_DATASET_REPO = os.environ.get("HF_DATASET_REPO", "LuyVirak/cinepredict-processed-data").strip()
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "LuyVirak/cinepredict-models").strip()

SYNC_ENABLED = os.environ.get("DATA_SOURCE", "shared").strip().lower() != "local"

DATASET_FILES = {
    "movies_clean": "interim/movies_clean.csv",
    "movies_preprocessed": "processed/movies_preprocessed.csv",
    "train": "processed/train.csv",
    "test": "processed/test.csv",
}
MODEL_FILES = {
    "genre_model": "genre/best_model.joblib",
    "genre_all_models": "genre/all_models.joblib",
    "genre_label_encoder": "genre/label_encoder.joblib",
    "genre_multilabel": "genre/multilabel_model.joblib",
    "tfidf_vectorizer": "vectorizers/tfidf_vectorizer.joblib",
    "origin_model": "origin/origin_model.joblib",
    "similarity_index": "similarity/similarity_index.joblib",
}

DRIVE_MANIFEST = ".drive_manifest.json"
HF_MANIFEST = ".hf_manifest.json"

COUNTRY_TO_ORIGIN = {
    "United States": "American", "United Kingdom": "British", "India": "Indian",
    "Japan": "Japanese", "Canada": "Canadian", "Australia": "Australian",
    "Hong Kong": "Hong Kong", "South Korea": "South_Korean",
    "People's Republic of China": "Chinese", "China": "Chinese",
    "Russia": "Russian", "Soviet Union": "Russian", "Philippines": "Filipino",
    "Bangladesh": "Bangladeshi", "Malaysia": "Malaysian", "Turkey": "Turkish",
    "Egypt": "Egyptian", "Italy": "Italian", "France": "French",
    "Spain": "Spanish", "Germany": "German", "West Germany": "German",
    "Mexico": "Mexican", "Sweden": "Swedish", "Belgium": "Belgian",
    "Norway": "Norwegian", "Brazil": "Brazilian", "Argentina": "Argentine",
    "Poland": "Polish", "Ireland": "Irish", "Indonesia": "Indonesian",
    "Cambodia": "Cambodian",
}

def _first_country(countries: str) -> str:
    parts = [p.strip() for p in str(countries).split(",") if p.strip()]
    if "Cambodia" in parts:
        return "Cambodia"
    return parts[0] if parts else "Unknown"

# raw data (Google Drive)
def sync_raw_from_drive(raw_dir: Path = DATA_RAW_DIR, folder_url: str = DRIVE_FOLDER_URL,
                        force: bool = False) -> list[str] | None:
    if not SYNC_ENABLED:
        print("DATA_SOURCE=local: skipping Google Drive sync")
        return None
    import gdown

    force = force or os.environ.get("DRIVE_REFRESH", "") == "1"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / DRIVE_MANIFEST
    manifest = read_manifest(manifest_path)
    try:
        remote_files = gdown.download_folder(folder_url, output=str(raw_dir), skip_download=True,
                                             quiet=True, use_cookies=False) or []
    except Exception as exc:
        print(f"Google Drive not reachable ({exc}); using local CSVs in {raw_dir}")
        return None

    on_drive: list[str] = []
    for rf in remote_files:
        rel = Path(getattr(rf, "path", str(rf)))
        name = rel.name
        rf_id = getattr(rf, "id", None)
        
        if not rf_id or len(rel.parts) > 1 or not name.lower().endswith(".csv"):
            continue
        on_drive.append(name)
        target = raw_dir / name
        if target.exists() and manifest.get(name) == rf_id and not force:
            continue
        if target.exists() and name not in manifest and not force:
            manifest[name] = rf_id  
            continue
        print(f"Downloading {name} from Google Drive ({'updated' if target.exists() else 'new'})...")
        tmp = target.with_suffix(target.suffix + ".part")
        try:
            gdown.download(id=rf_id, output=str(tmp), quiet=False)
            os.replace(tmp, target)
            manifest[name] = rf_id
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            print(f"Download of {name} failed ({exc}); keeping the local copy if there is one")
    write_manifest(manifest_path, manifest)
    return on_drive

def sync_and_load_raw(raw_dir: Path = DATA_RAW_DIR, folder_url: str = DRIVE_FOLDER_URL,
                      force: bool = False) -> pd.DataFrame:
    on_drive = sync_raw_from_drive(raw_dir, folder_url, force=force)

    csv_files = list(raw_dir.glob("*.csv"))
    if on_drive is not None:
        local_only = sorted(p.name for p in csv_files if p.name not in on_drive)
        if local_only:
            print(f"Ignoring local-only CSVs (not on the shared Drive): {local_only}")
        csv_files = [p for p in csv_files if p.name in on_drive]
    csv_files = sorted(csv_files, key=lambda p: (0 if "wiki_movie_plots" in p.name else 1, p.name))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    frames: list[pd.DataFrame] = []
    for path in csv_files:
        raw = pd.read_csv(path, low_memory=False)
        cols = set(raw.columns)
        if {"Release Year", "Title", "Origin/Ethnicity", "Genre", "Plot"}.issubset(cols):
            part = pd.DataFrame({
                "Release Year": pd.to_numeric(raw["Release Year"], errors="coerce"),
                "Title": raw["Title"],
                "Origin/Ethnicity": raw["Origin/Ethnicity"],
                "Director": raw["Director"] if "Director" in cols else "Unknown",
                "Cast": raw["Cast"] if "Cast" in cols else None,
                "Genre": raw["Genre"],
                "Wiki Page": raw["Wiki Page"] if "Wiki Page" in cols else None,
                "Plot": raw["Plot"],
            })
        elif {"year", "title", "plot"}.issubset(cols):
            c_series = (
                raw["country"].fillna("Unknown").astype(str).map(_first_country)
                if "country" in cols else pd.Series("Unknown", index=raw.index)
            )
            origin = c_series.map(lambda c: COUNTRY_TO_ORIGIN.get(c, c if c else "Unknown"))
            part = pd.DataFrame({
                "Release Year": pd.to_numeric(raw["year"], errors="coerce"),
                "Title": raw["title"],
                "Origin/Ethnicity": origin,
                "Director": raw["directors"].fillna("Unknown") if "directors" in cols else "Unknown",
                "Cast": raw["actors"] if "actors" in cols else None,
                "Genre": raw["genre"].fillna("unknown") if "genre" in cols else "unknown",
                "Wiki Page": raw["wikipedia_link"] if "wikipedia_link" in cols else None,
                "Plot": raw["plot"],
            })
        else:
            raise ValueError(f"Unrecognized schema in {path.name}: {list(raw.columns)}")

        part = part.dropna(subset=["Release Year", "Title", "Plot"]).copy()
        part["Release Year"] = part["Release Year"].astype(int)
        part["Source"] = path.name  
        print(f"Loaded {path.name}: {len(part):,} rows")
        frames.append(part)

    return pd.concat(frames, ignore_index=True)

# processed data + models (Hugging Face Hub)
def _hub_file_info(repo_id: str, rel: str, repo_type: str):
    from huggingface_hub import HfApi

    prefixed = f"{'models' if repo_type == 'model' else 'data'}/{rel}"
    candidates = [rel, prefixed] + ([rel.rsplit("/", 1)[1]] if "/" in rel else [])
    infos = HfApi().get_paths_info(repo_id, candidates, repo_type=repo_type, expand=True)
    by_path = {getattr(i, "path", None): i for i in infos if hasattr(i, "blob_id")}
    for path in candidates:
        if path in by_path:
            info = by_path[path]
            commit = getattr(info, "last_commit", None)
            return path, str(getattr(info, "blob_id", "")), getattr(info, "size", None), getattr(commit, "date", None) if commit else None
    return None

def sync_file(root: Path, rel: str, repo_id: str, repo_type: str, save_local: bool = False) -> Path:
    target = root / rel
    if not SYNC_ENABLED or not repo_id:
        return target
    manifest_path = root / HF_MANIFEST
    manifest = read_manifest(manifest_path)
    try:
        remote = _hub_file_info(repo_id, rel, repo_type)
    except Exception as exc:
        if not target.exists():
            print(f"Hugging Face not reachable for {rel}: {exc}")
        return target
    if remote is None:
        return target
    hub_path, blob_id, size, when = remote

    if target.exists():
        if manifest.get(rel) == blob_id:
            return target
        if rel not in manifest and size is not None and target.stat().st_size == size:
            manifest[rel] = blob_id
            write_manifest(manifest_path, manifest)
            return target
        local_mtime = datetime.fromtimestamp(target.stat().st_mtime, tz=timezone.utc)
        if when is not None and local_mtime > when:
            print(f"Keeping local {rel}: it is newer than the Hub copy (upload it with scripts/upload_to_hf.py)")
            return target

    from huggingface_hub import hf_hub_download

    print(f"Fetching {rel} from Hugging Face ({repo_id})"
          f"{' - newer version on the Hub' if target.exists() else ''}...")
    try:
        cached = Path(hf_hub_download(repo_id=repo_id, filename=hub_path, repo_type=repo_type))
    except Exception as exc:
        print(f"Hugging Face download failed for {rel}: {exc}")
        return target
    # For processed datasets, read directly from Hugging Face cache unless save_local=True or updating an existing local file
    if repo_type == "dataset" and not save_local and not target.exists():
        return cached
    replace_file(cached, target)
    manifest[rel] = blob_id
    write_manifest(manifest_path, manifest)
    return target

def upload_file_to_hf(
    local_path: Path,
    rel: str,
    repo_id: str = HF_DATASET_REPO,
    repo_type: str = "dataset",
) -> bool:
    """Automatically upload a cleaned/processed file to Hugging Face Hub when logged in with Write access."""
    if not SYNC_ENABLED or not repo_id:
        print(f"DATA_SOURCE=local: skipping automatic Hugging Face upload for {rel}")
        return False
    if not local_path.exists():
        return False
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        user = api.whoami()["name"]
        print(f"Auto-uploading {rel} -> Hugging Face ({repo_type}: {repo_id}) as {user}...")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=rel,
            repo_id=repo_id,
            repo_type=repo_type,
        )
        root = MODELS_DIR if repo_type == "model" else DATA_DIR
        remote = _hub_file_info(repo_id, rel, repo_type)
        if remote is not None:
            manifest_path = root / HF_MANIFEST
            manifest = read_manifest(manifest_path)
            manifest[rel] = remote[1]
            write_manifest(manifest_path, manifest)
        print(f"Uploaded {rel} to {repo_id}")
        return True
    except Exception as exc:
        print(f"Auto-upload to Hugging Face skipped for {rel} ({exc}). Run 'python scripts/upload_to_hf.py' manually if needed.")
        return False

def resolve_asset(local_rel: str, repo_id: str, repo_type: str) -> Path:
    p = Path(local_rel).resolve()
    root = MODELS_DIR if repo_type == "model" else DATA_DIR
    try:
        rel = p.relative_to(root.resolve()).as_posix()
        path = sync_file(root, rel, repo_id, repo_type)
    except ValueError:
        path = p  
    if not path.exists():
        raise FileNotFoundError(f"{local_rel} is not on disk and could not be fetched from {repo_id}")
    return path

def load_model(key: str) -> Any:
    rel = MODEL_FILES[key]
    path = sync_file(MODELS_DIR, rel, HF_MODEL_REPO, "model")
    if path.exists():
        print(f"Loaded {rel}")
        return joblib.load(path)
    print(f"Not found: models/{rel} (run its notebook to enable this task)")
    return None

def load_dataset(key: str) -> pd.DataFrame | None:
    path = sync_file(DATA_DIR, DATASET_FILES[key], HF_DATASET_REPO, "dataset")
    return pd.read_csv(path, low_memory=False) if path.exists() else None

def download_all(include_processed: bool = False) -> None:
    if include_processed:
        for rel in DATASET_FILES.values():
            p = sync_file(DATA_DIR, rel, HF_DATASET_REPO, "dataset", save_local=True)
            print(f"{'OK     ' if p.exists() else 'MISSING'} data/{rel}")
    for rel in MODEL_FILES.values():
        p = sync_file(MODELS_DIR, rel, HF_MODEL_REPO, "model", save_local=True)
        print(f"{'OK     ' if p.exists() else 'MISSING'} models/{rel}")