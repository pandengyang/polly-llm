# AGENTS.md

## Project

`polly-llm` is the companion code for the book 《自己动手训练大模型》. It is a **single,
ordinary uv project** (no longer a uv workspace): the repo root holds the only `pyproject.toml`
and the only `uv.lock`, and the importable package lives in the src layout at `src/polly_llm/`.

| Path | Distribution == import package | Notes |
| --- | --- | --- |
| `src/polly_llm/` | `polly_llm` | the whole project's code |

## Layout & naming (easy to get wrong)

- src layout: `src/polly_llm/`, declared in the root `pyproject.toml` with
  `[tool.setuptools.packages.find] where = ["src"]` and `include = ["polly_llm"]`. Keep
  `where = ["src"]`; dropping it breaks packaging.
- Distribution name == import name == `polly_llm` (underscores). Only the repo folder is
  `polly-llm` (hyphen). Import as `from polly_llm import ...`.
- The root `pyproject.toml` holds the `[project]` table (deps: `torch`, `python-dotenv`) plus the
  CUDA index config (`[tool.uv.sources]` + `[[tool.uv.index]]`) that resolves `torch` to the CUDA
  build.

## Setup & run

- Requires Python `>=3.12`; everything is managed by **uv**. Run `uv sync` at the repo root: it
  creates the `.venv` and installs `polly_llm` editable, with one lockfile at the root
  (`uv.lock`). Do not run `pip`, and do not create per-directory venvs/locks.
- Run code with `uv run ...` from the root, e.g. `uv run python -c "import polly_llm"`.
- Runnable entry points live in `scripts/` (not part of the package). `scripts/run_gpt.py`
  calls `load_dotenv()`, builds the hyperparameters into a config dict, and instantiates
  `GPTModel(config)`. Run it with `uv run python scripts/run_gpt.py` (needs a root `.env`;
  copy `.env.example`). `GPTModel` and its submodules take this config dict, **not** `os.environ`.
- There is a single `.env.example` at the repo root. Copy it to root `.env`; it holds the seven
  model hyperparameters (`VOCAB_SIZE`, `CONTEXT_LENGTH`, `EMBEDDING_DIM`, `NUM_HEADS`,
  `NUM_LAYERS`, `DROPOUT`, `QKV_BIAS`).

## Gotchas

- `tutorial/`, `参考资料/`, and `自己动手训练大模型/` hold book/tutorial notes (Markdown and
  images), not code; never treat them as packages or include them in builds.
- Comments, docstrings, and error messages are in Chinese; keep new ones consistent.
- No test suite, linter, build script, or CI. Verify manually, e.g.
  `uv run python -c "import polly_llm"`
