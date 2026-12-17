# Download raw CSVs from Google Drive.
# Processed data lives on Hugging Face and is streamed automatically from HF cache when needed.
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import download_all, sync_raw_from_drive 

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download raw CSVs from Google Drive (processed data stays on Hugging Face)."
    )
    parser.add_argument("--refresh-raw", action="store_true", help="Re-download every raw CSV from Google Drive.")
    parser.add_argument(
        "--include-processed",
        action="store_true",
        help="Also save local copies of processed CSVs and models from Hugging Face (normally not needed).",
    )
    args = parser.parse_args()

    files = sync_raw_from_drive(force=args.refresh_raw)
    print(f"Raw CSVs on Drive: {files}")
    if args.include_processed:
        download_all(include_processed=True)
    else:
        print("Skipped processed data download: processed CSVs are loaded automatically from Hugging Face.")

if __name__ == "__main__":
    main()
