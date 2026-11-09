# Windows PowerShell version of download_data.sh
# Verify the dataset slug on kaggle.com if you get a 404.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
uv run kaggle datasets download -d felixzhao/productdemandforecasting -p data/raw --unzip
Get-ChildItem data/raw
Write-Host "Next: do NOT edit raw files. Cleaning happens in src/driftcl/data/ (milestone M1)."
