import torch
import torch.nn as nn


class CausalAttention(nn.Module):
    def __init__(self, dim_in, dim_out, context_length, dropout, qkv_bias=False):
        # dim_in：输入词元表示的特征维度。
        # dim_out：Query、Key、Value 投影后的特征维度，也是上下文向量的输出维度。
        # context_length：模型支持的最大词元数量，用于创建完整的因果掩码。
        # dropout：注意力权重的丢弃概率，用于训练时减少过拟合。
        # qkv_bias：是否为三个投影线性层的权重矩阵添加可学习的偏置项。
        super().__init__()  # 调用 nn.Module 的初始化方法，建立可追踪的子模块和参数。

        self.dim_out = dim_out  # 保存投影后的特征维度，供类内部或外部读取。

        # Query 投影线性层：根据输入 dim_in，将输入特征映射到 dim_out。
        self.w_query = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        # Key 投影线性层：将输入特征映射到与 Query 相同的 dim_out维度。
        self.w_key = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        # Value 投影线性层：将输入特征映射到 dim_out维度，用于生成加权上下文。
        self.w_value = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        # Dropout 层：训练时随机丢弃部分注意力权重，dropout 为丢弃概率。
        self.dropout = nn.Dropout(dropout)

        # 创建并注册因果掩码缓冲区。
        self.register_buffer(
            "mask",  # 缓冲区名称，可通过 self.mask 访问。
            torch.triu(
                # torch.ones 创建一个全 1 浮点张量，形状为 [context_length, context_length]。
                torch.ones(context_length, context_length),
                # diagonal=1 表示保留主对角线及下方，屏蔽主对角线上方的未来位置。
                diagonal=1,
            ),
        )

    def forward(self, x):  # x 是输入张量，用于执行一次因果自注意力前向计算。
        # _：忽略 batch_size；num_tokens：当前输入序列长度；_：忽略 dim_in。
        _, num_tokens, _ = x.shape

        # w_key 将 x 投影为 Key，形状仍为 [batch_size, num_tokens, dim_out]。
        keys = self.w_key(x)
        # w_query 将 x 投影为 Query，形状仍为 [batch_size, num_tokens, dim_out]。
        queries = self.w_query(x)
        # w_value 将 x 投影为 Value，形状仍为 [batch_size, num_tokens, dim_out]。
        values = self.w_value(x)

        # Query 与 Key 的转置进行批量矩阵乘法，得到各词元两两之间的注意力分数。
        # transpose(1, 2) 将 [num_tokens, dim_out] 变为 [dim_out, num_tokens]。
        attn_scores = queries @ keys.transpose(1, 2)
        # 将当前位置右上方的未来位置设为负无穷；每批序列复用同一份截取后的布尔掩码。
        attn_scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        # 降低点积注意力分数的量级，并沿最后一个维度将分数归一化为注意力权重。
        # keys.shape[-1] 是 dim_out；对其开平方根可得到缩放因子 sqrt(dim_out)。
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        # 训练时随机丢弃注意力权重，缓解过拟合；原张量被替换为丢弃后的新张量。
        attn_weights = self.dropout(attn_weights)
        # 用注意力权重对 Value 加权求和，得到每个词元融合上下文信息后的表示。
        context_vec = attn_weights @ values

        # 返回形状为 [batch_size, num_tokens, dim_out] 的上下文向量张量。
        return context_vec


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        dim_in,
        dim_out,
        context_length,
        dropout,
        num_heads,
        qkv_bias=False,
    ):
        # dim_in：输入词元向量的特征维度（本项目中等于模型宽度 emb_dim）。
        # dim_out：多头注意力层的总输出维度（调用方按模型宽度 emb_dim 传入）。
        # context_length：因果掩码支持的最大序列长度。
        # dropout：每个注意力头内部注意力权重的丢弃概率。
        # num_heads：并行注意力头的数量。
        # qkv_bias：Q、K、V 与输出投影是否使用偏置（本项目配置为 False，与笔记纯矩阵公式一致）。
        super().__init__()

        # 总宽度必须能被头数整除；dim_out 是“所有头拼接后再经 W^O”的宽度，
        # 因此每个头只负责 dim_out // num_heads 维，即笔记中的 d_k=d_v。
        if dim_out % num_heads != 0:
            raise ValueError(
                f"dim_out={dim_out} 必须能被 num_heads={num_heads} 整除。"
            )
        self.num_heads = num_heads
        head_dim = dim_out // num_heads

        # 直接复用单头因果注意力：每个头独立的 Q/K/V 投影、因果掩码、sqrt(d_k) 缩放与
        # 注意力 dropout 都已在 CausalAttention 中实现，这里只需为每个头传入更小的 head_dim。
        self.heads = nn.ModuleList(
            [
                CausalAttention(dim_in, head_dim, context_length, dropout, qkv_bias)
                for _ in range(num_heads)
            ]
        )

        # 拼接宽度为 num_heads * head_dim = dim_out；输出投影 W^O 把各头结果融合回模型宽度。
        self.out_proj = nn.Linear(dim_out, dim_out, bias=qkv_bias)

    def forward(self, x):
        # 每个 head 输出 [batch_size, num_tokens, head_dim]，
        # 沿最后一维拼接成 [batch_size, num_tokens, dim_out]。
        context_vec = torch.cat([head(x) for head in self.heads], dim=-1)
        # 经 W^O 输出投影，形状仍为 [batch_size, num_tokens, dim_out]，可直接与残差相加。
        return self.out_proj(context_vec)
