# AGENTS.md

## Project

`polly-llm` is the companion code for the book 《自己动手训练大模型》. It is a monorepo of six
independent, installable packages — one per chapter — not a single package. There is no root
`pyproject.toml` or workspace config; each chapter is self-contained. Code moves between
chapters as the book progresses, so confirm where a module currently lives before editing.

| Dir | Distribution == import package | Chapter topic | State |
| --- | --- | --- | --- |
| `ch1/` | `polly_llm_ch1` | 语义向量化 | dataset code: `gpt_dataset.py`, `gpt_dataset_v1.py`, `scripts/` |
| `ch2/` | `polly_llm_ch2` | 自注意力机制 | empty scaffold |
| `ch3/` | `polly_llm_ch3` | GPT 模型 | empty scaffold |
| `ch4/` | `polly_llm_ch4` | 预训练 | empty scaffold |
| `ch5/` | `polly_llm_ch5` | 分类微调 | empty scaffold |
| `ch6/` | `polly_llm_ch6` | 指令微调 | GPT skeleton: `gpt.py`, `settings.py` |

## Layout & naming (easy to get wrong)

- Each package uses an src layout: `chX/src/polly_llm_chX/`, with its own `chX/pyproject.toml`.
- Distribution name == import name == `polly_llm_chX` (underscores). Only the repo folder is
  `polly-llm` (hyphen). Import as `from polly_llm_ch6 import GPTModel, load_settings`.
- Keep `[tool.setuptools.packages.find] where = ["src"]` in every chapter's `pyproject.toml`;
  dropping `where` breaks packaging.

## Setup & run

- Requires Python `>=3.12`. Each chapter declares its own deps in `chX/pyproject.toml`; `ch1/`
  also ships a `uv.lock` (managed with `uv`).
- Install one chapter editable from its own directory: `cd chX; pip install -e .`
- There is a single `.env.example` at the repo root, not per chapter. Copy it to root `.env`;
  `python-dotenv` walks parent directories so chapter packages find it. All seven vars are
  required (`VOCAB_SIZE`, `CONTEXT_LENGTH`, `EMBEDDING_DIM`, `NUM_HEADS`, `NUM_LAYERS`, `DROPOUT`,
  `QKV_BIAS`) or `load_settings()` raises `RuntimeError`.
- `QKV_BIAS` accepts `1/true/yes/on` or `0/false/no/off` (case-insensitive).

## Gotchas

- `ch2`–`ch5` contain only `__init__.py`. `ch6`'s `TransformerBlock.forward` is still a stub that
  returns its input unchanged — attention/MLP are not implemented.
- `ch1`'s code is exercised by ad-hoc scripts under `ch1/scripts/` (run them directly; there is no
  test runner). `ch1/pyproject.toml` currently declares no dependencies even though
  `gpt_dataset.py` imports `torch`, so install torch before running it.
- `GPTModel(settings)` is duck-typed: any object with the seven settings attributes works.
- `tutorial/`, `参考资料/`, and `自己动手训练大模型/` hold book/tutorial notes (Markdown and
  images), not code; never treat them as packages or include them in builds. `tutorial/` is a
  numbered lesson sequence (`0 前言` → `17 多头注意力`).
- Comments, docstrings, and error messages are in Chinese; keep new ones consistent.
- No test suite, linter, build script, or CI. Verify manually, e.g.
  `cd ch6; python -c "from polly_llm_ch6 import GPTModel, load_settings; GPTModel(load_settings())"`
