# LLMDEX cloud development

Use main as the only permanent branch for LLMDEX. In a new cloud task, check git status and fetch origin/main before editing. If the snapshot is detached or stale, start from the latest origin/main without discarding existing work. Keep changes local until the user requests a push or pull request. Target main for review. GitHub removes temporary branches after merge.

Use Node 24 and npm 11, plus Python 3.12. From the repository root run bash scripts/cloud-setup.sh with dependency downloads enabled. After edits run bash scripts/cloud-check.sh. Report which checks ran and any external services that were unavailable.

Preview from the repo root with python3 -m http.server 8000 and open /website/. Use .venv/bin/python for the pipeline. Keep tests isolated from published Power BI exports. Avoid live crawlers, paid APIs and scheduled publishing during routine checks. Check for upstream changes on origin/main before updating data and dependencies.

Keep secrets, uploads, database exports and personal data out of Git. Client environment variables are public. Do not deploy during routine development.
