import torch
import torch.nn as nn


class SelfAttentionV1(nn.Module):
    """用显式可学习矩阵实现的缩放点积自注意力。"""

    def __init__(self, d_in, d_out):
        super().__init__()

        # 三个投影矩阵分别把输入映射为查询、键和值。
        self.W_query = nn.Parameter(torch.randn(d_in, d_out))
        self.W_key = nn.Parameter(torch.randn(d_in, d_out))
        self.W_value = nn.Parameter(torch.randn(d_in, d_out))

    def forward(self, x):
        """输入 x 的每一行代表一个词元，返回融合上下文后的词元表示。"""
        # 同一序列分别投影为 Q、K、V。
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value

        # 每个查询与所有键点积，得到词元两两之间的注意力分数。
        attn_scores = queries @ keys.T
        # 按键维度缩放分数，再对每个查询的所有键归一化为权重。
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        # 用注意力权重加权汇总值向量，得到上下文表示。
        context_vec = attn_weights @ values

        return context_vec


class SelfAttentionV2(nn.Module):
    """使用 nn.Linear 投影层实现的自注意力，支持可选偏置。"""

    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()

        # Linear 层封装投影矩阵，并可按 qkv_bias 决定是否添加偏置。
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        """输入 x 的每一行代表一个词元，返回融合上下文后的词元表示。"""
        # 同一序列分别投影为 Q、K、V。
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # 查询与所有键的点积表示匹配程度。
        attn_scores = queries @ keys.T
        # 缩放分数并沿最后一维归一化，得到注意力权重。
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        # 根据权重对值向量求加权和，生成每个词元的上下文表示。
        context_vec = attn_weights @ values

        return context_vec
