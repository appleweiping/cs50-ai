"""
Download and extract the GTSRB (German Traffic Sign Recognition Benchmark)
dataset used by the CS50 AI `traffic` project.

The dataset is NOT committed to this repository (it is large and belongs to
its original authors). Run this script once to fetch it locally:

    python download_data.py

It downloads the CS50-hosted archive and extracts a `gtsrb/` directory with
43 numbered subdirectories (one per sign category). The `gtsrb/` directory is
gitignored.
"""

import os
import sys
import urllib.request
import zipfile

URL = "https://cdn.cs50.net/ai/2023/x/projects/5/gtsrb.zip"
ZIP_PATH = "gtsrb.zip"
TARGET_DIR = "gtsrb"


def main():
    if os.path.isdir(TARGET_DIR):
        print(f"'{TARGET_DIR}/' already exists — nothing to do.")
        return

    if not os.path.exists(ZIP_PATH):
        print(f"Downloading {URL} ...")
        urllib.request.urlretrieve(URL, ZIP_PATH)
        print(f"Saved to {ZIP_PATH}")

    print(f"Extracting {ZIP_PATH} ...")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(".")

    if not os.path.isdir(TARGET_DIR):
        sys.exit(
            f"Extraction did not produce '{TARGET_DIR}/'. "
            "Inspect the archive contents manually."
        )

    n = len([d for d in os.listdir(TARGET_DIR)
             if os.path.isdir(os.path.join(TARGET_DIR, d))])
    print(f"Done. '{TARGET_DIR}/' contains {n} category directories.")


if __name__ == "__main__":
    main()
