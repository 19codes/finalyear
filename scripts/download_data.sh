#!/usr/bin/env bash
# Downloads the Kaggle "Product Demand Forecasting" dataset into data/raw/.
# Requires a Kaggle API credential (see SETUP_GUIDE.md section 7). Verify the dataset slug on kaggle.com
# if the command reports "404": search "Product Demand Forecasting" and copy the owner/slug from the URL.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run kaggle datasets download -d felixzhao/productdemandforecasting -p data/raw --unzip
ls -lh data/raw
echo "Next: do NOT edit raw files. Cleaning happens in src/driftcl/data/ (milestone M1)."
