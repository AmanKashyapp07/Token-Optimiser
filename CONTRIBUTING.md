# Contributing

Thanks for checking out this repository!

## Local Setup
1. Start the stack with Docker Compose: `docker compose up --build` (Gateway on `:8000`, Studio on `:8080`, Redis on `:6379`).
2. Or install locally with `python3 scripts/setup.py` and launch via `npm run dev`.

## Running Tests & Checks
- **All checks:** `npm run test:all` (frontend `tsc` + Vitest + Vite build, backend Ruff + Pytest)
- **Fast backend subset:** `npm run test:fast`
- **Benchmarks:** `npm run benchmark:all`

## Pull Requests
1. Create a focused branch from `main`.
2. Keep diffs minimal and follow existing module boundaries under `backend/src/gateway` and `src/features`.
3. Paste exact test output in the PR template and ensure no secrets, API keys, or `.env` files are committed.
