#!/usr/bin/env bash
set -euo pipefail

# Download KKBox Churn Prediction Challenge dataset on the college workstation.
# Prerequisite: place your Kaggle API token at ~/.kaggle/kaggle.json (chmod 600 ~/.kaggle/kaggle.json)
# and accept the competition rules on Kaggle.

TARGET_DIR="data/raw/kkbox"
mkdir -p "$TARGET_DIR"

echo "Downloading KKBox dataset into $TARGET_DIR..."
kaggle competitions download -c kkbox-churn-prediction-challenge -p "$TARGET_DIR"

echo "Pass 1: Extracting .zip archives..."
for archive in "$TARGET_DIR"/*.zip; do
  [ -e "$archive" ] || continue
  unzip -o "$archive" -d "$TARGET_DIR"
done

echo "Pass 2: Extracting .7z archives..."
for archive in "$TARGET_DIR"/*.7z; do
  [ -e "$archive" ] || continue
  if command -v 7z >/dev/null 2>&1; then
    7z x "$archive" -o"$TARGET_DIR" -y
  else
    python3 -c "import sys, py7zr; py7zr.SevenZipFile(sys.argv[1], 'r').extractall(sys.argv[2])" "$archive" "$TARGET_DIR"
  fi
done

echo "Done. Files in $TARGET_DIR:"
ls -lh "$TARGET_DIR"
