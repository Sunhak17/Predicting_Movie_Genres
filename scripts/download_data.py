# Download the shared data: raw CSVs from Google Drive, processed files and models from Hugging Face
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import download_all, sync_raw_from_drive  # noqa: E402

def main() -> None:
    parser = argparse.ArgumentParser(description="Download raw data, processed data and models.")
    parser.add_argument("--skip-raw", action="store_true", help="Skip the Google Drive raw CSVs (only needed for 01 and 02).")
    parser.add_argument("--refresh-raw", action="store_true", help="Re-download every raw CSV.")
    args = parser.parse_args()

    if not args.skip_raw:
        files = sync_raw_from_drive(force=args.refresh_raw)
        print(f"Raw CSVs on Drive: {files}")
    download_all()

if __name__ == "__main__":
    main()
