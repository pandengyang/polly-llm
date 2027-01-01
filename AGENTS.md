# AGENTS.md

本文件面向在本仓库工作的 AI 编码代理与开发者，说明项目是什么、怎么跑、代码如何组织，以及哪些地方容易踩坑。
内容依据 2027-01-01 的 HEAD 源码与实际运行验证整理；若代码已推进，请以当前源码为准并回头更新本文件。

## 1. 项目定位

`polly-llm` 是《自己动手训练大模型》（README 用语；仓库内笔记目录名为《自己动手写大模型》）的配套代码，按书中章节逐步实现一个最小 GPT（分词、滑动窗口数据集、因果/多头注意力、GPT 组装、损失、训练循环、采样生成）。

- 它是**单一普通 uv 工程**（不是 uv workspace）：根目录只有一份 `pyproject.toml` 和一份 `uv.lock`，可导入包采用 src 布局，位于 `src/polly_llm/`。
- 分发包名 == 导入包名 == `polly_llm`（下划线）；只有仓库文件夹叫 `polly-llm`（连字符）。代码中一律 `from polly_llm.xxx import Yyy`。
- 版本 `0.1.0`，许可证 GPL-3.0-only，要求 Python `>=3.12`（当前 `.venv` 实际为 Python 3.14）。
- 运行依赖（版本以 `uv.lock` 为准）：
  - `torch` 2.14.1+cu130：在 `pyproject.toml` 中通过 `[tool.uv.sources]` 固定到 `pytorch-cu130` 索引，配合 `explicit = true` 的 `[[tool.uv.index]]`（`https://download.pytorch.org/whl/cu130`）。不要随意改回默认 PyPI 源，否则可能解析到 CPU 版 torch。
  - `tiktoken>=0.14.0`（锁定 0.14.0）：GPT-2 BPE 分词。
  - `python-dotenv`（锁定 1.2.4）：**当前代码已不使用，属于旧入口遗留依赖**（见第 4 节）。

## 2. 目录结构与模块职责

```text
polly-llm/
├── pyproject.toml              # 唯一工程配置：src 布局、依赖、cu130 索引
├── uv.lock                     # 唯一锁文件
├── README.md                   # 项目简介；其中“从 .env 读取超参”的说法已过时
├── AGENTS.md
├── LICENSE                     # GPL-3.0-only
├── .env.example                # 旧版 7 个超参模板；当前没有任何代码读取它
├── .vscode/settings.json       # 仅编辑器设置（指向系统 Python/pip），不改变 uv 工作流
├── scripts/                    # 可运行脚本，不属于 polly_llm 包
│   ├── train.py                # 训练入口；所有配置集中在文件顶部的 CONFIG 字典
│   └── reasoning.py            # 空文件（0 字节），预留给推理/生成 CLI
├── src/polly_llm/
│   ├── __init__.py             # 只有一行 docstring，不做任何 re-export，需导入具体子模块
│   ├── gelu.py                 # GELU：tanh 近似实现
│   ├── multi_head_attention.py # CausalAttention（单头因果注意力）+ MultiHeadAttention（多头包装版）
│   ├── gpt_model.py            # GPTModel / TransformerBlock / LayerNorm / FeedForward + 旧版贪心生成函数
│   ├── gpt_dataset.py          # GPTDataset 滑动窗口数据集 + create_dataloader()
│   ├── loss.py                 # calc_loss_batch() / calc_loss_loader()
│   ├── reasoning.py            # 新版 generate_text_simple()：temperature/top_k + 多项式采样
│   └── train.py                # train_model_simple() / evaluate_model() / 编解码辅助函数
└── 自己动手写大模型/             # 读书笔记与配图（md/svg/png，含 tmp.md 等草稿和空文件），不是代码、不参与打包
```

运行时才会出现、当前**不在 git 仓库中**的路径：

- `参考资料/number-data.txt`：`scripts/train.py` 默认读取的训练语料（UTF-8 文本）。`参考资料/` 目录当前不存在，需要自行准备，或修改 `CONFIG["text_file"]` 指向已有文本。
- `gpt_checkpoint.pt`：训练结束后写出的检查点（`CONFIG["output"]`，默认在仓库根目录）。
- `.gitignore` 目前**没有**忽略 `*.pt` 或 `参考资料/`，提交前自行确认不要把语料、权重或检查点带进提交。

## 3. 环境、安装与常用命令

- 安装依赖：在仓库根目录执行 `uv sync`（创建 `.venv`，并以可编辑模式安装 `polly_llm`）。不要用 `pip install`，也不要创建子目录虚拟环境或第二份锁文件。
- 所有命令都在**仓库根目录**通过 `uv run ...` 执行；`scripts/train.py` 中的数据与产物路径都是相对当前工作目录的相对路径，换到 `scripts/` 等目录运行会找不到文件。
- 仅验证包可导入（一定通过，但 `__init__.py` 为空，`import polly_llm` 几乎不检查具体模块）：

  ```powershell
  uv run python -c "import polly_llm"
  ```

  更有意义的全子模块导入检查（已验证退出码为 0；可能出现 `Failed to initialize NumPy` 的 UserWarning——numpy 不是本项目依赖，该警告无害）：

  ```powershell
  uv run python -c "import polly_llm.gpt_model, polly_llm.multi_head_attention, polly_llm.gpt_dataset, polly_llm.loss, polly_llm.train, polly_llm.reasoning; print('all submodules import ok')"
  ```

- 启动训练（**当前受第 5 节两个问题阻断**，不能直接跑通）：

  ```powershell
  uv run python scripts/train.py
  ```

- 没有测试套件、linter、类型检查、构建脚本或 CI；改动后只能手动验证（导入检查 + 小规模张量/数据冒烟）。
- Windows 控制台编码：被捕获的中文输出/报错可能显示为乱码。运行前设置 `$env:PYTHONUTF8=1`（或 `PYTHONIOENCODING=utf-8`）即可正常显示中文（已验证）。
- Windows 下 DataLoader 的 `num_workers` 保持 `0`（`CONFIG` 默认值），避免多进程 spawn 带来的额外问题。

## 4. 配置方式：只有 CONFIG 字典，没有环境变量

- 全仓搜索确认：**当前没有任何 `.py` 文件调用 `load_dotenv()` 或读取 `os.environ`**。`.env.example`、`python-dotenv` 依赖以及 README 最后一段“从根目录 `.env` 读取超参”的描述，都是旧入口 `scripts/run_gpt.py` 的遗留——该脚本已在提交 `ad5047a` 中被删除（同一次提交新增了 `scripts/train.py` 和空的 `scripts/reasoning.py`）。除非用户明确要求恢复，否则不要新写依赖 `.env` 的逻辑。
- 当前唯一的配置中心是 `scripts/train.py` 顶部的 `CONFIG` 字典字面量。`GPTModel` 及其子模块只接收这个 config 字典或显式关键字参数，**不读环境变量**。
- `CONFIG` 中 7 个模型键与旧 `.env.example` 的 7 个变量一一对应（仅命名风格不同）：

  | CONFIG 键 | 旧 `.env` 变量 | 默认值 | 用途 |
  | --- | --- | --- | --- |
  | `vocab_size` | `VOCAB_SIZE` | `50257` | 词表大小（GPT-2） |
  | `context_length` | `CONTEXT_LENGTH` | `1024` | 位置嵌入行数 / 最大上下文长度 |
  | `emb_dim` | `EMBEDDING_DIM` | `768` | 模型隐藏宽度 |
  | `n_heads` | `NUM_HEADS` | `12` | 注意力头数 |
  | `n_layers` | `NUM_LAYERS` | `12` | Transformer 块数量 |
  | `drop_rate` | `DROPOUT` | `0.1` | Dropout 概率 |
  | `qkv_bias` | `QKV_BIAS` | `False` | Q/K/V 投影线性层是否带偏置 |

- 其余训练/数据/输出键：`text_file`、`train_ratio`（0.90）、`batch_size`（8）、`epochs`（10）、`learning_rate`（5e-4）、`weight_decay`（0.1）、`eval_freq`（100）、`eval_iters`（5）、`max_length`（1024）、`stride`（1024）、`num_workers`（0）、`start_context`（`"0 1"`）、`output`（`gpt_checkpoint.pt`）。
- 注意保持 `context_length`（模型位置表大小）与数据窗口 `max_length` 一致；`stride` 决定相邻窗口的重叠程度。
- 检查点保存为一个字典：`{"model_state_dict", "config", "train_losses", "val_losses", "tokens_seen"}`。其中 `config` 含有 `pathlib.Path` 对象；当前 torch（2.14）的 `torch.load` 默认 `weights_only=True`，会因无法反序列化 `Path` 而报错（已实测）。未来在 `scripts/reasoning.py` 编写加载逻辑时，对可信检查点需使用 `weights_only=False`，或在保存前把路径转成字符串。

## 5. 当前代码状态与已知问题（2027-01-01 实测，重要）

截至该日期的 HEAD，**所有模块可导入，但端到端训练尚不能跑通**，存在两个阻断点。问题修复后，请更新或删除本节。

1. **训练语料缺失（运行 `train.py` 最先遇到）**
   `main()` 首先调用 `read_text(CONFIG["text_file"])`，默认路径 `参考资料/number-data.txt` 不存在时直接抛 `FileNotFoundError`，文件存在但为空时抛 `ValueError`。需要自备 UTF-8 语料放到该路径，或修改 `CONFIG["text_file"]`。训练/验证切分是在**原始字符文本**上按 `train_ratio` 切分后再分别分词；文本过短会在切分校验或 DataLoader 批次校验处报错。

2. **多头注意力宽度接线不一致（即使补齐语料，第一次模型前向也会崩溃）**
   - `multi_head_attention.MultiHeadAttention` 用 `num_heads` 个 `CausalAttention(dim_in, dim_out, ...)` 组成 `ModuleList`，并在最后一维 `torch.cat`。每个头输出的是**完整的** `dim_out` 宽度，因此该类的实际输出宽度是 `dim_out × num_heads`，且**没有**输出投影 `W^O`。
   - 但 `gpt_model.TransformerBlock` 以 `dim_out=config["emb_dim"]` 构造注意力，随后把注意力输出直接与宽度为 `emb_dim` 的残差相加。默认配置（`emb_dim=768, n_heads=12`）下注意力输出宽度为 `768×12=9216`，实测报错：
     `RuntimeError: The size of tensor a (9216) must match the size of tensor b (768) at non-singleton dimension 2`（小配置下同样复现：128 vs 32）。
   - 已实测的最小绕过方式：让每个头的宽度为 `emb_dim // n_heads`，即把 `gpt_model.py` 构造 `MultiHeadAttention` 时传入的 `dim_out` 从 `config["emb_dim"]` 改为 `config["emb_dim"] // config["n_heads"]`，拼接后恰好回到 `emb_dim`。在此接线下，用小配置在 CPU 上可完整跑通“数据集 → 训练步 → 评估 → 采样生成”。
   - 但按笔记《自己动手写大模型/19 多头注意力.md》的设计，标准多头注意力还应满足：每头维度 `d_k = d_model / h`，拼接后再经输出投影 `W^O` 投回模型宽度。当前 `MultiHeadAttention` 更接近书中“多个单头注意力直接拼接”的教学包装版本，与 `GPTModel` 的最终架构尚未对齐。可选修复方向有两种：仅调整 `GPTModel` 的传参（最小改动），或把 `MultiHeadAttention` 重写为融合 QKV、分头计算并带 `W^O` 的标准实现。**在用户明确选择前，不要擅自修改架构。**
   - 因此不要声称 `scripts/train.py` 已可直接训练；验证模型逻辑时只能做导入检查，或在临时脚本中用小配置并先处理上述宽度问题。

3. **存在两个同名但语义不同的 `generate_text_simple`**
   - `polly_llm/reasoning.py`：参数名为 `token_ids`，支持 `temperature`、`top_k`，最终用 `torch.multinomial` **按概率采样**。注意即使 `temperature` 和 `top_k` 都为 `None`，它仍然是采样而非贪心解码；`train.py` 导入并使用的是这个版本。
   - `polly_llm/gpt_model.py` 文件末尾：参数名为 `idx`，使用 `argmax` 的贪心版本，当前没有任何调用方（旧章节遗留）。
   - 引用时务必看清 import 来源与参数名；不要未经确认就合并或删除其中任何一个——它们对应书中不同章节的实现。

4. **两个 `reasoning` 不要混淆**：`scripts/reasoning.py` 是 0 字节占位脚本；真正的生成逻辑在包模块 `src/polly_llm/reasoning.py`。未来的推理 CLI 预计落在前者。

5. **文档与代码的其他偏差**：`README.md` 最后一段仍称超参从根目录 `.env` 读取，与现状不符（本次仅更新 AGENTS.md，未改 README）。

## 6. 架构与数据流（改代码前先读）

- **分词**：统一使用 tiktoken 的 `gpt2` 编码（50257 词表）。`create_dataloader()` 内部自建一个 tokenizer；`scripts/train.py` 的 `main()` 另外创建一个，用于训练过程中的样例生成。
- **数据集**：`GPTDataset` 把整段文本编码为 token id 后，按 `range(0, len(token_ids) - max_length, stride)` 取滑动窗口；`input_chunk = ids[i : i+max_length]`，`target_chunk = ids[i+1 : i+max_length+1]`（右移一位）。`DataLoader` 每批产出 `(input_batch, target_batch)`。
- **GPTModel 前向**：token 嵌入 + 可学习位置嵌入（位置表大小为 `context_length`，按当前序列长度切片）→ 嵌入 Dropout → `n_layers` 个 `TransformerBlock`（`nn.Sequential`）→ 最终 `LayerNorm` → 无偏置 `Linear(emb_dim, vocab_size)`，输出形状 `[B, T, vocab_size]` 的 logits。
- **TransformerBlock（Pre-LN 双残差）**：
  `x = x + drop_shortcut(att(norm1(x)))`；`x = x + drop_shortcut(ff(norm2(x)))`。
- **FeedForward**：`Linear(emb_dim, 4*emb_dim) → GELU → Linear(4*emb_dim, emb_dim)`。
- **LayerNorm**：手写实现，`eps=1e-5`，可学习 `scale`（初值 1）与 `shift`（初值 0），方差使用 `unbiased=False`。
- **注意力细节**：`CausalAttention` 用 `register_buffer` 保存 `torch.triu(ones(T,T), diagonal=1)` 因果掩码；分数除以 `sqrt(keys.shape[-1])` 缩放，掩码位置填 `-inf`，softmax 后做 Dropout，再与 V 相乘。
- **损失**：`calc_loss_batch` 把 logits 的批次维与序列维展平为 `[B*T, V]`、目标展平为 `[B*T]`，调用 `F.cross_entropy`；`calc_loss_loader` 可只取前 `num_batches` 个批次求平均，空 loader 返回 `NaN`。
- **训练循环 `train_model_simple`**：AdamW；每批执行 `zero_grad → 前向算损失 → backward → step`，并累加 `tokens_seen`；`global_step` 从 `-1` 起、首批更新后为 `0`（注意 `0 % eval_freq == 0` 恒成立，所以**第一批后总会先评估一次**，之后每隔 `eval_freq` 步评估）；评估在 `eval_iter` 个批次上计算训练/验证平均损失并打印；每个 epoch 结束用 `start_context` 生成 50 个 token 并打印。函数返回 `(train_losses, val_losses, track_tokens_seen)`。
- **设备与随机性**：有 CUDA 时自动使用 `cuda`，否则 CPU；`scripts/train.py` 固定 `random`、`torch`、`torch.cuda` 种子为 123。

## 7. 开发约定与注意事项

- 注释、docstring、报错信息一律使用**中文**；新增或修改代码时保持中文。
- 本项目是教学型代码，模块、类、函数及关键行通常带有逐行中文注释。修改时请保持相近的注释密度与讲解风格，不要删除已有教学注释，也不要把它们翻译成英文。
- 目前代码基本没有类型注解，配置以普通 dict 传递；请跟随周边风格，不要擅自引入 dataclass/pydantic、大规模类型标注或新的配置框架。
- 不要把 `自己动手写大模型/`、`参考资料/` 当作 Python 包；打包配置只包含 `polly_llm`（`pyproject.toml` 中 `[tool.setuptools.packages.find]` 的 `where = ["src"]` 与 `include = ["polly_llm"]` 必须保留，删掉 `where` 会破坏 src 布局打包）。
- 修改某个模块前，可先到 `自己动手写大模型/` 查找对应主题笔记作为设计参考，例如：`4 滑动窗口`、`19 多头注意力`、`概率采样`、`Top-K 采样`、`加载数据集`、`交叉熵损失`、`25 层归一化`、`26 前馈神经网络`、`27 快捷连接`。笔记编号不连续，且包含 `tmp.md`、空文件等草稿，仅作参考，以源码为准。
- git 提交信息多为章节序号或无意义数字（如 `11`、`2`），不要据其推断架构演进；以当前源码、本文件和实际运行为准。
