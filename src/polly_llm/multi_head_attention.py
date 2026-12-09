# PyTorch 主模块，用于构造张量并执行自动微分。
import torch
# nn 包含 Linear、Dropout 等神经网络层。
import torch.nn as nn


# 实现带因果掩码的多头自注意力。
class MultiHeadAttention(nn.Module):
    # dim_in：输入特征维度；dim_out：注意力输出特征维度；
    # context_length：可处理的最大序列长度；dropout：注意力权重丢弃率；
    # num_heads：并行注意力头数量；qkv_bias：是否为 Q、K、V 投影添加偏置。
    def __init__(
        self,
        dim_in,
        dim_out,
        context_length,
        dropout,
        num_heads,
        qkv_bias=False,
    ):
        # 调用父类 nn.Module 的初始化方法，注册模块和参数所需的内部状态。
        super().__init__()

        # 注意力头数量必须为正数，否则无法进行整除和维度切分。
        if num_heads <= 0:
            raise ValueError("num_heads 必须大于 0")
        # 每个注意力头需要等分 dim_out；无法整除时会导致张量形状无法拼接。
        if dim_out % num_heads != 0:
            raise ValueError("dim_out 必须能被 num_heads 整除")

        # dim_out 保存投影后及最终输出的特征维度。
        self.dim_out = dim_out
        # num_heads 保存并行注意力头的数量。
        self.num_heads = num_heads
        # head_dim 保存每个注意力头独立处理的特征维度。
        self.head_dim = dim_out // num_heads

        # w_query 将输入投影为查询向量，形状由 [..., dim_in] 变为 [..., dim_out]。
        self.w_query = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        # w_key 将输入投影为键向量，用于与查询向量计算相似度。
        self.w_key = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        # w_value 将输入投影为值向量，用于根据注意力权重汇总上下文。
        self.w_value = nn.Linear(dim_in, dim_out, bias=qkv_bias)

        # out_proj 将多个注意力头拼接后的 dim_out 维向量再次线性投影。
        self.out_proj = nn.Linear(dim_out, dim_out)
        # dropout 在训练期间随机丢弃部分注意力权重，以降低过拟合。
        self.dropout = nn.Dropout(dropout)
        # register_buffer 将固定的因果掩码保存为模块状态，不作为可训练参数。
        self.register_buffer(
            # triu 将矩阵右上角（主对角线右侧）设为 1，用于标记需要屏蔽的未来位置。
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    # forward 定义模块接收输入张量时实际执行的计算。
    def forward(self, x):
        # batch_size：批次中的序列数量；num_tokens：当前输入序列长度；
        # _：输入特征维度，但在此处不需要使用，因此用下划线表示。
        batch_size, num_tokens, _ = x.shape
        # 根据输入 x 通过可学习线性层生成键向量。
        keys = self.w_key(x)
        # 根据输入 x 通过可学习线性层生成查询向量。
        queries = self.w_query(x)
        # 根据输入 x 通过可学习线性层生成值向量。
        values = self.w_value(x)

        # 将键的 dim_out 特征维度切分为 num_heads 个每维 head_dim 的注意力头。
        keys = keys.view(batch_size, num_tokens, self.num_heads, self.head_dim)
        # 将值的 dim_out 特征维度按照相同方式切分为多个注意力头。
        values = values.view(batch_size, num_tokens, self.num_heads, self.head_dim)
        # 将查询的 dim_out 特征维度按照相同方式切分为多个注意力头。
        queries = queries.view(batch_size, num_tokens, self.num_heads, self.head_dim)

        # 将维度从 [批次, 词元, 头, 头维度] 调整为
        # [批次, 头, 词元, 头维度]，以便按头进行批量矩阵乘法。
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # 查询与转置后的键做点积，得到每个位置对每个位置的原始注意力分数。
        attn_scores = queries @ keys.transpose(2, 3)
        # mask_bool 截取与当前序列长度相同的掩码；形状为 [num_tokens, num_tokens]。
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # 把掩码位置的原始分数设为负无穷，使 softmax 后权重精确趋近于 0。
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        # 除以键向量维度的平方根进行缩放，再在最后一维 softmax，得到注意力权重。
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        # 对注意力权重应用 Dropout；此步骤不会改变张量形状。
        attn_weights = self.dropout(attn_weights)

        # 用注意力权重加权值向量，得到每个注意力头的上下文向量。
        context_vec = attn_weights @ values
        # 将维度从 [批次, 头, 词元, 头维度] 调回 [批次, 词元, 头, 头维度]。
        context_vec = context_vec.transpose(1, 2)
        # contiguous 确保张量内存连续；view 再将所有头拼接为 dim_out 维。
        context_vec = context_vec.contiguous().view(
            batch_size, num_tokens, self.dim_out
        )
        # 将拼接后的上下文向量通过输出投影层，保留 [批次, 词元, dim_out] 输出形状。
        context_vec = self.out_proj(context_vec)

        # 返回当前模块的最终上下文表示张量。
        return context_vec
