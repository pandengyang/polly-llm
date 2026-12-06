# polly-llm

《自己动手训练大模型》配套代码。

前面的文章不需要配套代码，仓库只保留**第 16 章**的工程：

| 工程 | 包名 | 说明 |
| --- | --- | --- |
| `ch16/` | `polly_llm_ch16` | 第 16 章配套代码 |
| `ch17/` | `polly_llm_ch17` | 第 17 章配套代码 |
| `ch18/` | `polly_llm_ch18` | 第 18 章配套代码 |
| `ch19/` | `polly_llm_ch19` | 第 19 章配套代码 |

这是一个 **uv 工作区**：根目录 `pyproject.toml` 是总控，只声明工作区成员；`ch16/` 是独立工程（自己的 `pyproject.toml`），共用根目录同一份虚拟环境与锁文件（根 `uv.lock`）。

## 使用

在根目录一次装好全部成员：

```bash
uv sync --all-packages
```

之后在根目录用 `uv run` 跑代码（共享环境里 `ch16` 的包已装好）：

```bash
uv run python ...
```

模型超参数从仓库根目录的 `.env` 读取，配置参考根目录的 `.env.example`。
