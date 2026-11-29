import os

from dotenv import load_dotenv


def load_settings():
    """从 .env 读取模型超参数。

    返回对象只靠属性被使用。只要带有同样的属性，别的对象也能传给模型。
    """
    load_dotenv()
    return Settings()


class Settings:
    def __init__(self):
        self.vocab_size = int(_required("VOCAB_SIZE"))
        self.context_length = int(_required("CONTEXT_LENGTH"))
        self.embedding_dim = int(_required("EMBEDDING_DIM"))
        self.num_heads = int(_required("NUM_HEADS"))
        self.num_layers = int(_required("NUM_LAYERS"))
        self.dropout = float(_required("DROPOUT"))
        self.qkv_bias = _as_bool(_required("QKV_BIAS"))


def _required(name):
    try:
        return os.environ[name]
    except KeyError as exc:
        raise RuntimeError(f"缺少环境变量 {name}，请参照 .env.example 配置 .env") from exc


def _as_bool(value):
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"无法把 {value!r} 解析为布尔值")
