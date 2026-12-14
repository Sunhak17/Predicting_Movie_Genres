# Upload data/interim, data/processed and models/ to the shared Hugging Face repos (--own-account: your own)
import argparse
import re
import sys
from pathlib import Path

from huggingface_hub import HfApi, login

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import (  # noqa: E402
    DATA_DIR,
    HF_DATASET_REPO,
    HF_MANIFEST,
    HF_MODEL_REPO,
    MODELS_DIR,
)
from src.utils.io import read_manifest, write_manifest  # noqa: E402

LOADER_PY = ROOT / "src" / "data" / "loader.py"  # holds the repo defaults
DATA_PATTERNS = ["interim/*.csv", "processed/*.csv"]
MODEL_PATTERNS = ["*/*.joblib"]

def update_default_repos(dataset_repo: str, model_repo: str) -> None:
    text = LOADER_PY.read_text(encoding="utf-8")
    text = re.sub(r'HF_DATASET_REPO\s*=\s*os\.environ\.get\("HF_DATASET_REPO",\s*"[^"]*"\)',
                  f'HF_DATASET_REPO = os.environ.get("HF_DATASET_REPO", "{dataset_repo}")', text)
    text = re.sub(r'HF_MODEL_REPO\s*=\s*os\.environ\.get\("HF_MODEL_REPO",\s*"[^"]*"\)',
                  f'HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "{model_repo}")', text)
    LOADER_PY.write_text(text, encoding="utf-8")
    print(f"Configured src/data/loader.py defaults -> dataset={dataset_repo}, model={model_repo}")

def record_hub_state(api: HfApi, root: Path, repo_id: str, repo_type: str, suffix: str) -> None:
    # so this computer doesn't re-download what it just uploaded
    manifest_path = root / HF_MANIFEST
    manifest = read_manifest(manifest_path)
    for entry in api.list_repo_tree(repo_id, repo_type=repo_type, recursive=True):
        path = getattr(entry, "path", "")
        if path.endswith(suffix) and hasattr(entry, "blob_id") and (root / path).exists():
            manifest[path] = entry.blob_id
    write_manifest(manifest_path, manifest)

def main() -> None:
    parser = argparse.ArgumentParser(description="Upload processed data and models to Hugging Face Hub.")
    parser.add_argument("--token", default=None, help="Hugging Face Write token (optional if already logged in).")
    parser.add_argument("--own-account", action="store_true",
                        help="Upload to <your user>/<name> instead of the shared team repos.")
    parser.add_argument("--dataset-name", default="cinepredict-processed-data", help="Dataset repo name (--own-account).")
    parser.add_argument("--model-name", default="cinepredict-models", help="Model repo name (--own-account).")
    parser.add_argument("--private", action="store_true", help="Create private repositories instead of public.")
    args = parser.parse_args()

    has_data = any(p for pat in DATA_PATTERNS for p in DATA_DIR.glob(pat))
    has_models = any(p for pat in MODEL_PATTERNS for p in MODELS_DIR.glob(pat))
    if not has_data and not has_models:
        raise FileNotFoundError(f"Nothing to upload: no CSVs in data/interim or data/processed and no models in {MODELS_DIR}")

    if args.token:
        login(token=args.token, add_to_git_credential=False)

    api = HfApi(token=args.token)
    try:
        user = api.whoami()["name"]
    except Exception:
        print("No cached Hugging Face login found. Paste your Write token from https://huggingface.co/settings/tokens:")
        login(add_to_git_credential=False)
        api = HfApi()
        user = api.whoami()["name"]
    print(f"Authenticated as: {user}")

    if args.own_account:
        dataset_repo = f"{user}/{args.dataset_name}"
        model_repo = f"{user}/{args.model_name}"
        api.create_repo(repo_id=dataset_repo, repo_type="dataset", private=args.private, exist_ok=True)
        api.create_repo(repo_id=model_repo, repo_type="model", private=args.private, exist_ok=True)
    else:
        dataset_repo, model_repo = HF_DATASET_REPO, HF_MODEL_REPO

    if has_data:
        print(f"Uploading data/interim + data/processed -> https://huggingface.co/datasets/{dataset_repo} ...")
        api.upload_folder(folder_path=str(DATA_DIR), repo_id=dataset_repo, repo_type="dataset",
                          allow_patterns=DATA_PATTERNS)
        record_hub_state(api, DATA_DIR, dataset_repo, "dataset", ".csv")
    else:
        print("Skipping dataset upload (no local CSVs; keeping the existing Hugging Face dataset).")

    if has_models:
        print(f"Uploading {MODELS_DIR} -> https://huggingface.co/{model_repo} ...")
        api.upload_folder(folder_path=str(MODELS_DIR), repo_id=model_repo, repo_type="model",
                          allow_patterns=MODEL_PATTERNS)
        record_hub_state(api, MODELS_DIR, model_repo, "model", ".joblib")
    else:
        print(f"Skipping models upload (no .joblib files in {MODELS_DIR}/<task>/).")

    if args.own_account:
        update_default_repos(dataset_repo, model_repo)
    print("\nAll uploads complete!")
    print(f"  Dataset: https://huggingface.co/datasets/{dataset_repo}")
    print(f"  Models : https://huggingface.co/{model_repo}")

if __name__ == "__main__":
    main()
