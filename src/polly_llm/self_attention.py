import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    """带因果掩码和注意力权重 Dropout 的多批次自注意力。"""

    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out

        # 将每个词元的输入分别投影为查询、键和值。
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # 在训练时随机丢弃部分注意力权重，减轻过拟合。
        self.dropout = nn.Dropout(dropout)

        # 上三角位置表示未来词元；注册为 buffer 后会随模块移动设备，
        # 但不作为可训练参数。
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        """接收形状为 [批次, 词元数, 输入维度] 的张量并返回上下文表示。"""
        b, num_tokens, d_in = x.shape

        # 在序列的每个位置生成 Q、K、V。
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # 每个查询与同批次中的所有键计算点积，得到 [批次, 查询位置, 键位置] 分数。
        attn_scores = queries @ keys.transpose(1, 2)
        # 屏蔽当前位置之后的分数，避免每个位置看到未来词元。
        attn_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf
        )

        # 按键位置归一化分数，并对注意力权重应用 Dropout。
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 用注意力权重汇总对应的值向量，得到每个位置的上下文表示。
        context_vec = attn_weights @ values
        return context_vec
