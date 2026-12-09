# polly-llm

《自己动手训练大模型》配套代码。

整个仓库是一份**普通的 uv 工程**（不是 uv 工作区）：根目录只有一份 `pyproject.toml` 和一份 `uv.lock`，代码放在 src 布局的 `src/polly_llm/` 里。

| 路径 | 包名 | 说明 |
| --- | --- | --- |
| `src/polly_llm/` | `polly_llm` | 全书配套代码 |

## 使用

在根目录装好依赖：

```bash
uv sync
```

之后在根目录用 `uv run` 跑代码：

```bash
uv run python ...
```

模型超参数从仓库根目录的 `.env` 读取，配置参考根目录的 `.env.example`。
