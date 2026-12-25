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
        # dim_in：输入词元表示的特征维度，与原始嵌入维度相同。
        # dim_out：每个注意力头输出的特征维度。
        # context_length：因果掩码支持的最大序列长度。
        # dropout：每个注意力头内部丢弃注意力权重的概率。
        # num_heads：并行计算的因果注意力头数量。
        # qkv_bias：是否让每个注意力头的 Query、Key、Value 投影使用偏置项。
        self,
        dim_in,
        dim_out,
        context_length,
        dropout,
        num_heads,
        qkv_bias=False,
    ):
        super().__init__()  # 调用 nn.Module 初始化方法，注册和管理后续保存的子模块。

        # ModuleList 是 PyTorch 用于保存多个子模块的容器，内部模块会被正确注册为模型参数。
        self.heads = nn.ModuleList(
            [
                # 为每个注意力头创建一个独立的 CausalAttention 实例。
                # 独立实例会拥有独立的 Query、Key、Value 权重，因此各头可学习不同的关注模式。
                CausalAttention(dim_in, dim_out, context_length, dropout, qkv_bias)
                # num_heads 控制列表中创建的 CausalAttention 实例数量。
                for _ in range(num_heads)
            ]
        )

    def forward(self, x):  # 接收输入张量 x，并在所有注意力头上执行并行式前向计算。
        # 列表推导式依次调用每个注意力头的 forward 方法：
        # 每个 head(x) 返回形状为 [batch_size, num_tokens, dim_out] 的上下文张量。
        # torch.cat沿最后一个特征维度拼接所有头的输出：
        # 最终形状为 [batch_size, num_tokens, dim_out * num_heads]。
        # dim=-1 等价于 dim=2，表示把拼接位置设置在最后一个维度。
        return torch.cat([head(x) for head in self.heads], dim=-1)
