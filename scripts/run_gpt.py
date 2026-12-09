"""程序入口：读取根目录 .env 的配置，实例化一个 GPTModel。"""

import os

from dotenv import load_dotenv

from polly_llm.gpt_model import GPTModel


def load_config():
    """加载 .env，并把七个超参数整理成一个配置字典。"""
    load_dotenv()
    return {
        "vocab_size": int(os.environ["VOCAB_SIZE"]),
        "context_length": int(os.environ["CONTEXT_LENGTH"]),
        "emb_dim": int(os.environ["EMBEDDING_DIM"]),
        "n_heads": int(os.environ["NUM_HEADS"]),
        "n_layers": int(os.environ["NUM_LAYERS"]),
        "drop_rate": float(os.environ["DROPOUT"]),
        "qkv_bias": os.environ["QKV_BIAS"].strip().lower() in {"1", "true", "yes", "on"},
    }


def main():
    config = load_config()
    model = GPTModel(config)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"GPTModel 实例化成功，参数量：{num_params:,}")


if __name__ == "__main__":
    main()
