import torch
from torch import nn


class GPTModel(nn.Module):

    def __init__(self, settings):  # settings 只需带词表、长度、维度这些属性
        super().__init__()
        # 词嵌入：把 token 编号换成向量。训练中这张表会学会相近 token 的相近表示。
        self.token_embedding = nn.Embedding(
            settings.vocab_size,  # 行数，词表里每个 token 占一行
            settings.embedding_dim,  # 列数，每条向量的长度
        )
        # 位置嵌入：再给每个绝对位置一张向量，模型才能利用词的先后顺序。
        self.position_embedding = nn.Embedding(
            settings.context_length,  # 行数，最多容纳这么长的上下文
            settings.embedding_dim,  # 与词向量同维，两者才能逐元素相加
        )
        # 训练时按概率把嵌入里的元素置零，迫使模型不依赖少数特征；求值时不生效。
        self.embedding_dropout = nn.Dropout(settings.dropout)
        # 多层 Transformer 串起来。输入依次穿过每一层，后一层看到的是前一层的结果。
        self.blocks = nn.Sequential(*(TransformerBlock(settings)  # 一层的结构由同一个配置决定
                                      for _ in range(settings.num_layers)))  # 重复 num_layers 次
        # 进输出头之前再归一化一次，避免深层堆叠后各维度的尺度漂移。
        self.final_norm = LayerNorm(settings.embedding_dim)
        # 线性投影：每个位置的隐藏向量与词表中每个 token 的方向做匹配，得到分数。
        self.output_head = nn.Linear(
            settings.embedding_dim,  # 输入宽度等于隐藏向量长度
            settings.vocab_size,  # 输出宽度等于词表大小，一维对应一个候选 token
            bias=False,  # 不加偏置，分数只来自隐藏向量本身
        )

    def forward(self, token_ids):
        sequence_length = token_ids.shape[-1]  # 这条序列实际长度，用来生成同样多个位置编号
        # 按编号查词嵌入表。形状变为 (batch, sequence_length, embedding_dim)。
        token_embeddings = self.token_embedding(token_ids)
        # 位置编号 0、1、…、L-1。必须和 token 在同一设备，否则无法查表、无法相加。
        positions = torch.arange(sequence_length, device=token_ids.device)
        # 同一位置上的词向量和位置向量相加，得到同时带有“是什么词”和“在第几位”的表示。
        hidden = token_embeddings + self.position_embedding(positions)
        hidden = self.embedding_dropout(hidden)  # 对相加后的表示做随机丢弃
        hidden = self.blocks(hidden)  # 逐层加工隐藏状态，形状保持不变
        hidden = self.final_norm(hidden)  # 把每个位置的向量归一化到稳定的尺度

        # 投影到词表。形状是 (batch, sequence_length, vocab_size)，数值是未经 softmax 的分数。
        return self.output_head(hidden)


class TransformerBlock(nn.Module):

    def __init__(self, settings):
        super().__init__()

        self.embedding_dim = settings.embedding_dim  # 隐藏向量长度，划分注意力头时要能被头数整除
        self.num_heads = settings.num_heads  # 多头注意力的头数，每头各自看一种词与词的关系
        self.dropout_rate = settings.dropout  # 这一层内部随机丢弃的比例
        self.qkv_bias = settings.qkv_bias  # 生成查询、键、值时，线性层要不要加偏置

    def forward(self, hidden):  # hidden 的形状是 (batch, sequence_length, embedding_dim)
        return hidden  # 占位：原样交给下一层，数据流已经接通，计算还没换上


class LayerNorm(nn.Module):

    def __init__(self, normalized_shape, epsilon=1e-5):
        super().__init__()

        self.epsilon = epsilon  # 加进方差，避免标准差为 0 时除零
        # 每个特征一个缩放系数，初值全是 1，训练开始时不改变归一化后的幅度。
        self.scale = nn.Parameter(torch.ones(normalized_shape))
        # 每个特征一个偏移，初值全是 0，训练开始时不平移。
        self.shift = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, hidden):  # 最后一维是一个 token 的特征向量
        # 沿特征维求均值。keepdim 把被消掉的那一维留成 1，才能广播回每个特征。
        mean = hidden.mean(dim=-1, keepdim=True)
        # 总体方差：除以特征个数，而不是个数减一。这是 LayerNorm 采用的估计。
        variance = hidden.var(dim=-1, keepdim=True, unbiased=False)
        # 标准差。先加 epsilon 再开方，方差为 0 时分母仍是一个很小的正数。
        standard_deviation = torch.sqrt(variance + self.epsilon)
        # 减均值、除标准差之后，每个 token 向量的均值约为 0，方差约为 1。
        normalized = (hidden - mean) / standard_deviation

        # 可学习的仿射：逐特征乘 scale 再加 shift。网络可以部分撤销刚才的归一化。
        return self.scale * normalized + self.shift
