"""Upload processed CSV datasets and trained .joblib models to Hugging Face Hub.

Usage (from web/backend):
    python upload_to_hf.py
or with an explicit token:
    python upload_to_hf.py --token hf_xxx
"""
import argparse
import re
from pathlib import Path

from huggingface_hub import HfApi, login

BACKEND_DIR = Path(__file__).resolve().parent
ROOT = BACKEND_DIR.parents[1]
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"


def update_backend_repos(dataset_repo: str, model_repo: str) -> None:
    """Write the created Hugging Face repo IDs as defaults in web/backend/main.py."""
    main_py = BACKEND_DIR / "main.py"
    if not main_py.exists():
        return
    text = main_py.read_text(encoding="utf-8")
    text = re.sub(
        r'HF_DATASET_REPO\s*=\s*os\.environ\.get\("HF_DATASET_REPO",\s*"[^"]*"\)',
        f'HF_DATASET_REPO = os.environ.get("HF_DATASET_REPO", "{dataset_repo}")',
        text,
    )
    text = re.sub(
        r'HF_MODEL_REPO\s*=\s*os\.environ\.get\("HF_MODEL_REPO",\s*"[^"]*"\)',
        f'HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "{model_repo}")',
        text,
    )
    main_py.write_text(text, encoding="utf-8")
    print(f"Configured web/backend/main.py defaults -> dataset={dataset_repo}, model={model_repo}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload processed data and models to Hugging Face Hub.")
    parser.add_argument("--token", default=None, help="Hugging Face Write token (optional if already logged in).")
    parser.add_argument("--dataset-name", default="cinepredict-processed-data", help="Dataset repo name.")
    parser.add_argument("--model-name", default="cinepredict-models", help="Model repo name.")
    parser.add_argument("--private", action="store_true", help="Create private repositories instead of public.")
    args = parser.parse_args()

    has_data = DATA_PROCESSED.exists() and any(DATA_PROCESSED.glob("*.csv"))
    has_models = MODELS_DIR.exists() and any(MODELS_DIR.glob("*.joblib"))
    if not has_data and not has_models:
        raise FileNotFoundError(
            f"Nothing to upload: no CSVs in {DATA_PROCESSED} and no .joblib models in {MODELS_DIR}"
        )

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

    dataset_repo = f"{user}/{args.dataset_name}"
    model_repo = f"{user}/{args.model_name}"

    print(f"Authenticated as: {user}")
    api.create_repo(repo_id=dataset_repo, repo_type="dataset", private=args.private, exist_ok=True)
    api.create_repo(repo_id=model_repo, repo_type="model", private=args.private, exist_ok=True)

    if has_data:
        print(f"Uploading {DATA_PROCESSED} -> https://huggingface.co/datasets/{dataset_repo} ...")
        api.upload_folder(
            folder_path=str(DATA_PROCESSED),
            repo_id=dataset_repo,
            repo_type="dataset",
            allow_patterns=["*.csv"],
        )
    else:
        print(f"Skipping dataset upload (no local CSVs in {DATA_PROCESSED}; keeping existing Hugging Face dataset).")

    if has_models:
        print(f"Uploading {MODELS_DIR} -> https://huggingface.co/{model_repo} ...")
        api.upload_folder(
            folder_path=str(MODELS_DIR),
            repo_id=model_repo,
            repo_type="model",
            allow_patterns=["*.joblib"],
        )
    else:
        print(f"Skipping models upload (no .joblib files found in {MODELS_DIR}).")

    update_backend_repos(dataset_repo, model_repo)
    print("\nAll uploads complete!")
    print(f"  Dataset: https://huggingface.co/datasets/{dataset_repo}")
    print(f"  Models : https://huggingface.co/{model_repo}")


if __name__ == "__main__":
    main()
