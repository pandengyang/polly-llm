# polly-llm

《自己动手训练大模型》配套代码。

仓库按章节拆分为多个独立工程，均采用 src 布局，工程（分发）名即导入包名 `polly_llm_chX`：

| 章节 | 目录 | 包名 | 主题 | 状态 |
| --- | --- | --- | --- | --- |
| 第 1 章 | `ch1/` | `polly_llm_ch1` | 语义向量化 | 含现有代码 |
| 第 2 章 | `ch2/` | `polly_llm_ch2` | 自注意力机制 | 待实现 |
| 第 3 章 | `ch3/` | `polly_llm_ch3` | GPT 模型 | 待实现 |
| 第 4 章 | `ch4/` | `polly_llm_ch4` | 预训练 | 待实现 |
| 第 5 章 | `ch5/` | `polly_llm_ch5` | 分类微调 | 待实现 |
| 第 6 章 | `ch6/` | `polly_llm_ch6` | 指令微调 | 待实现 |

## 使用

进入某一章目录后单独安装（每章一个独立的 `pyproject.toml`）：

```bash
cd ch1
pip install -e .
```

模型超参数从仓库根目录的 `.env` 读取，配置参考根目录的 `.env.example`。
