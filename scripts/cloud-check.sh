#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/ruff check --select E9,F63,F7,F82 api_server.py pipeline scraper scripts utils tests
node --check website/app.js
npm run build:effects
git diff --exit-code -- website/pixelblast.bundle.js website/pixelblast.bundle.css
