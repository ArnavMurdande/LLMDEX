# LLMDEX cloud development

Start new work from mobile/llmdex and target that branch for pull requests. Use a separate feature branch for each task. Check for existing work before switching branches.

Use Node 24 and npm 11, plus Python 3.12. From the repository root run bash scripts/cloud-setup.sh with dependency downloads enabled. After edits run bash scripts/cloud-check.sh. Report which checks ran and any external services that were unavailable.

Preview from the repo root with python3 -m http.server 8000 and open /website/. Use .venv/bin/python for the pipeline. Keep tests isolated from published Power BI exports. Avoid live crawlers, paid APIs and scheduled publishing during routine checks. Check for upstream changes on origin/main before updating data and dependencies.

Keep secrets, uploads, database exports and personal data out of Git. Client environment variables are public. Do not deploy during routine development.
