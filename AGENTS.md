# AGENTS.md

## Project

`polly-llm` is the companion code for the book 《自己动手训练大模型》 — a from-scratch GPT
implementation. It is a small library, not an app: no CLI, server, test suite, linter, or CI
exist yet. The package was renamed from `sparrow`; do not reintroduce `sparrow` imports.

## Naming (easy to get wrong)

- Distribution/project name: `polly-llm` (`pyproject.toml` → `[project].name`).
- Import package: `polly_llm` (underscore). The repo folder is `polly-llm`, but code must import
  `polly_llm`.
- Public API is re-exported from `polly_llm/__init__.py`: `GPTModel`, `LayerNorm`,
  `TransformerBlock`, `load_settings`.

## Setup & run

- Requires Python `>=3.12`. Install editable: `pip install -e .` (only deps: `torch`,
  `python-dotenv`; there is no lockfile).
- Config comes from `.env`, loaded by `dotenv`. Copy `.env.example` to `.env` first. All seven
  vars are required — `VOCAB_SIZE`, `CONTEXT_LENGTH`, `EMBEDDING_DIM`, `NUM_HEADS`, `NUM_LAYERS`,
  `DROPOUT`, `QKV_BIAS`. A missing one raises `RuntimeError` from `load_settings()`.
- `.env` is gitignored; keep `.env.example` in sync when adding settings.
- `QKV_BIAS` accepts `1/true/yes/on` or `0/false/no/off` (case-insensitive).
- Usage: `from polly_llm import load_settings, GPTModel; model = GPTModel(load_settings())`.

## Gotchas

- `load_settings()` reads env vars at call time, so scripts/tests need `.env` present or the
  vars set in the environment.
- Models use duck typing: `GPTModel(settings)` only needs the seven attributes above, so any
  object exposing them works (useful for stubbing in tests).
- `TransformerBlock.forward` is currently a stub that returns its input unchanged — attention and
  MLP are not implemented yet. Do not assume a full transformer forward pass works.
- Comments, docstrings, and error messages are in Chinese; keep new ones consistent.

## Verifying changes

There is no test/lint/build command. Verify manually, e.g.
`python -c "from polly_llm import GPTModel, load_settings; GPTModel(load_settings())"` after
setting up `.env`.
