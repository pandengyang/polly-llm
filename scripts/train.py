"""GPT 预训练入口：使用全局配置字典训练模型并保存检查点。"""

import random
from pathlib import Path

import tiktoken
import torch

from polly_llm.gpt_dataset import create_dataloader
from polly_llm.gpt_model import GPTModel
from polly_llm.train import train_model_simple


# 所有模型、训练、数据和输出配置都集中在这个全局字典中。
CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
    "text_file": Path("参考资料/number-data.txt"),
    "train_ratio": 0.90,
    "batch_size": 8,
    "epochs": 10,
    "learning_rate": 5e-4,
    "weight_decay": 0.1,
    "eval_freq": 100,
    "eval_iters": 5,
    "max_length": 1024,
    "stride": 1024,
    "num_workers": 0,
    "start_context": "0 1",
    "output": Path("gpt_checkpoint.pt"),
}


def read_text(text_file):
    """读取训练文本并检查是否为空。"""
    text_path = text_file.resolve()
    if not text_path.is_file():
        raise FileNotFoundError(f"找不到训练文本文件：{text_path}")

    text = text_path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"训练文本为空：{text_path}")
    return text


def main():
    """执行完整的 GPT 预训练流程。"""
    random.seed(123)
    torch.manual_seed(123)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(123)

    text = read_text(CONFIG["text_file"])
    split_index = int(len(text) * CONFIG["train_ratio"])
    train_text = text[:split_index]
    val_text = text[split_index:]
    if not train_text or not val_text:
        raise ValueError("训练文本过短，无法切分训练集和验证集。")

    train_loader = create_dataloader(
        text=train_text,
        batch_size=CONFIG["batch_size"],
        max_length=CONFIG["max_length"],
        stride=CONFIG["stride"],
        shuffle=True,
        drop_last=True,
        num_workers=CONFIG["num_workers"],
    )
    val_loader = create_dataloader(
        text=val_text,
        batch_size=CONFIG["batch_size"],
        max_length=CONFIG["max_length"],
        stride=CONFIG["stride"],
        shuffle=False,
        drop_last=False,
        num_workers=CONFIG["num_workers"],
    )
    if len(train_loader) == 0:
        raise ValueError("训练集没有可用批次，请增大文本长度或减小 max_length/batch_size。")
    if len(val_loader) == 0:
        raise ValueError("验证集没有可用批次，请增大文本长度或调整 train_ratio。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPTModel(CONFIG).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )
    tokenizer = tiktoken.get_encoding("gpt2")

    num_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"设备：{device}")
    print(f"模型参数量：{num_params:,}")
    print(f"训练批次数：{len(train_loader)}，验证批次数：{len(val_loader)}")

    train_losses, val_losses, tokens_seen = train_model_simple(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=CONFIG["epochs"],
        eval_freq=CONFIG["eval_freq"],
        eval_iter=CONFIG["eval_iters"],
        start_context=CONFIG["start_context"],
        tokenizer=tokenizer,
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": CONFIG,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "tokens_seen": tokens_seen,
    }
    CONFIG["output"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, CONFIG["output"])
    print(f"模型检查点已保存到：{CONFIG['output'].resolve()}")


if __name__ == "__main__":
    main()
