#!/usr/bin/env bash
set -euo pipefail

python -m venv .venv
source .venv/bin/activate || source .venv/Scripts/activate
pip install --upgrade pip
pip install -r requirements.txt
echo "Installation complete. Run: python main.py"


