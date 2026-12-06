# AGENTS.md

## Project

`polly-llm` is the companion code for the book 《自己动手训练大模型》. The earlier articles don't
need companion code, so code starts later; the repo currently has chapter packages `ch16`–`ch19`.
It is a **uv workspace**: the root `pyproject.toml` declares the workspace members
(`[tool.uv.workspace]`), each `chX/` is an independent installable package with its own
`pyproject.toml`, and the workspace shares a single root `.venv` and a single root `uv.lock`.

| Dir | Distribution == import package | State |
| --- | --- | --- |
| `ch16/` | `polly_llm_ch16` | empty scaffold (`src/polly_llm_ch16/__init__.py` only) |
| `ch17/` | `polly_llm_ch17` | empty scaffold (`src/polly_llm_ch17/__init__.py` only) |
| `ch18/` | `polly_llm_ch18` | empty scaffold (`src/polly_llm_ch18/__init__.py` only) |
| `ch19/` | `polly_llm_ch19` | empty scaffold (`src/polly_llm_ch19/__init__.py` only) |

## Layout & naming (easy to get wrong)

- `ch16/` uses a src layout: `ch16/src/polly_llm_ch16/`, with its own `ch16/pyproject.toml`.
- The root `pyproject.toml` holds **only** `[tool.uv.workspace]` (no `[project]` table); it is the
  workspace controller, not a package. Add future chapter projects by listing them in `members`.
- Distribution name == import name == `polly_llm_chN` (underscores). Only the repo folder is
  `polly-llm` (hyphen). Import as `from polly_llm_ch16 import ...`.
- Keep `[tool.setuptools.packages.find] where = ["src"]` in each project's `pyproject.toml`;
  dropping `where` breaks packaging.

## Setup & run

- Requires Python `>=3.12`; everything is managed by **uv** as one workspace. Run `uv sync
  --all-packages` at the repo root: it creates the shared `.venv` and installs all members
  editable, with one lockfile at the root (`uv.lock`). Do not run `pip`, and do not create
  per-project venvs/locks.
- `torch` and `python-dotenv` are **common dependencies**: every chapter project declares them in
  its own `pyproject.toml` (uv workspaces don't inherit deps across members). The PyTorch CUDA
  index is configured once at the workspace root (`[tool.uv.sources]` + `[[tool.uv.index]]`), so
  all members resolve `torch` to the CUDA build.
- Run code with `uv run ...` from the root, e.g. `uv run python -c "import polly_llm_ch16"`.
- There is a single `.env.example` at the repo root (not per project). Copy it to root `.env`; it
  holds the seven model hyperparameters (`VOCAB_SIZE`, `CONTEXT_LENGTH`, `EMBEDDING_DIM`, `NUM_HEADS`,
  `NUM_LAYERS`, `DROPOUT`, `QKV_BIAS`).

## Gotchas

- `ch16` is currently an empty scaffold (only `src/polly_llm_ch16/__init__.py`).
- `tutorial/`, `参考资料/`, and `自己动手训练大模型/` hold book/tutorial notes (Markdown and
  images), not code; never treat them as packages or include them in builds.
- Comments, docstrings, and error messages are in Chinese; keep new ones consistent.
- No test suite, linter, build script, or CI. Verify manually, e.g.
  `uv run python -c "import polly_llm_ch16"`
