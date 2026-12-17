import argparse
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOKS_DIR = Path(__file__).resolve().parents[1] / "notebooks"
PIPELINE = [
    "02_data_cleaning",          
    "04_nlp_features",          
    "05_model_training",        
    "06_model_evaluation",      
    "07_predictions",            
]

def run(name: str, timeout: int) -> None:
    path = NOTEBOOKS_DIR / f"{name}.ipynb"
    nb = nbformat.read(path, as_version=4)
    start = time.time()
    print(f"Running {name} ...", flush=True)
    NotebookClient(nb, timeout=timeout, kernel_name="python3",
                   resources={"metadata": {"path": str(NOTEBOOKS_DIR)}}).execute()
    nbformat.write(nb, path)
    print(f"  done in {time.time() - start:.0f}s")

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the pipeline notebooks in order.")
    parser.add_argument("--from", dest="start", default=PIPELINE[0], choices=PIPELINE, help="First notebook to run.")
    parser.add_argument("--to", dest="end", default=PIPELINE[-1], choices=PIPELINE, help="Last notebook to run.")
    parser.add_argument("--timeout", type=int, default=3600, help="Seconds allowed per cell.")
    parser.add_argument("--no-upload", action="store_true", help="Skip automatic upload to Hugging Face after finishing.")
    args = parser.parse_args()

    for name in PIPELINE[PIPELINE.index(args.start):PIPELINE.index(args.end) + 1]:
        run(name, args.timeout)
    if args.no_upload:
        print("Pipeline finished (skipped Hugging Face upload due to --no-upload).")
    else:
        upload_script = Path(__file__).resolve().parent / "upload_to_hf.py"
        print("Pipeline finished. Uploading processed data & models to Hugging Face...")
        subprocess.run([sys.executable, str(upload_script)], check=False)

if __name__ == "__main__":
    main()
