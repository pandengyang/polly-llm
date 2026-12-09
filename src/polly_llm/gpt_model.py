# torch 提供张量、索引运算和参数初始化所需的基础功能。
import torch
# torch.nn 提供模型基类、嵌入层、线性层、Dropout 等神经网络组件。
import torch.nn as nn

# 导入项目中实现的 GELU 激活函数。
from .gelu import GELU
# 导入项目中实现的带因果掩码多头自注意力层。
from .multi_head_attention import MultiHeadAttention


# GPTModel 将词元嵌入、位置嵌入、Transformer 块和输出层组合成语言模型。
class GPTModel(nn.Module):
    """最小的 GPT 模型，所有超参数通过 config 字典传入。"""

    # 根据配置创建 GPT 模型使用的全部子模块。
    def __init__(self, config):
        # 初始化 nn.Module 内部状态，使子模块和参数能够被 PyTorch 正确管理。
        super().__init__()

        # tok_emb 把词表中的每个词元编号映射到 emb_dim 维向量。
        self.tok_emb = nn.Embedding(config["vocab_size"], config["emb_dim"])
        # pos_emb 为上下文窗口中的每个位置学习一个 emb_dim 维位置向量。
        self.pos_emb = nn.Embedding(config["context_length"], config["emb_dim"])
        # drop_emb 在嵌入相加后随机丢弃部分元素，以缓解过拟合。
        self.drop_emb = nn.Dropout(config["drop_rate"])
        # trf_blocks 按顺序堆叠 n_layers 个 TransformerBlock。
        self.trf_blocks = nn.Sequential(
            # 列表推导式按配置创建每一层；Sequential 会依次调用这些层。
            *[TransformerBlock(config) for _ in range(config["n_layers"])]
        )
        # final_norm 对最后一层 Transformer 的输出做归一化。
        self.final_norm = LayerNorm(config["emb_dim"])
        # out_head 将每个词元的隐藏向量映射为词表大小的 logits；bias=False 表示不使用偏置。
        self.out_head = nn.Linear(config["emb_dim"], config["vocab_size"], bias=False)

    # 根据输入词元编号计算每个位置对词表中各词元的预测分数。
    def forward(self, in_idx):
        # in_idx 的形状为 [批次大小, 序列长度]；记录批次和序列长度。
        batch_size, seq_len = in_idx.shape
        # tok_embeds 的形状为 [批次大小, 序列长度, emb_dim]。
        tok_embeds = self.tok_emb(in_idx)
        # 为当前序列生成 0 到 seq_len-1 的位置编号，并放到输入相同的设备上。
        # pos_embeds 的形状为 [序列长度, emb_dim]，与批次维度相加时会自动广播。
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))

        # 将词元语义向量与位置向量相加，得到包含词元和位置信息的初始表示。
        x = tok_embeds + pos_embeds
        # 对初始表示应用嵌入 Dropout。
        x = self.drop_emb(x)
        # 依次通过配置数量的 Transformer 块，更新每个词元的上下文表示。
        x = self.trf_blocks(x)
        # 对 Transformer 输出做最终归一化。
        x = self.final_norm(x)
        # 将每个位置的 emb_dim 维表示投影到 vocab_size 维，得到词表 logits。
        logits = self.out_head(x)

        # 返回形状为 [批次大小, 序列长度, vocab_size] 的未归一化预测分数。
        return logits


# TransformerBlock 将因果自注意力和逐位置前馈网络组合成一个 Transformer 层。
class TransformerBlock(nn.Module):
    """由多头注意力 + 前馈网络组成的一层 Transformer，带 Pre-LN 与快捷连接。"""

    # 根据配置初始化注意力、前馈网络、归一化和残差 Dropout。
    def __init__(self, config):
        # 初始化 nn.Module 的内部状态。
        super().__init__()

        # att 负责在每条序列内部计算因果多头自注意力。
        self.att = MultiHeadAttention(
            # 输入特征维度与模型嵌入维度相同。
            dim_in=config["emb_dim"],
            # 注意力拼接后的输出维度保持为模型嵌入维度。
            dim_out=config["emb_dim"],
            # 指定因果掩码支持的最大序列长度。
            context_length=config["context_length"],
            # 指定注意力权重使用的 Dropout 概率。
            dropout=config["drop_rate"],
            # 指定并行注意力头的数量。
            num_heads=config["n_heads"],
            # 指定 Q、K、V 线性投影是否使用偏置。
            qkv_bias=config["qkv_bias"],
        )

        # ff 是把每个词元表示先扩展再投影回 emb_dim 的前馈网络。
        self.ff = FeedForward(config)
        # norm1 在注意力子层之前对输入做归一化（Pre-LN）。
        self.norm1 = LayerNorm(config["emb_dim"])
        # norm2 在前馈子层之前对输入做归一化（Pre-LN）。
        self.norm2 = LayerNorm(config["emb_dim"])
        # drop_shortcut 在两个子层的输出进入残差相加前应用 Dropout。
        self.drop_shortcut = nn.Dropout(config["drop_rate"])

    # 对输入隐藏状态依次执行注意力和前馈计算，并保留两条残差连接。
    def forward(self, x):
        # 保存注意力子层的残差输入，供子层输出与原输入相加。
        shortcut = x
        # 在注意力计算之前对隐藏状态做第一次归一化。
        x = self.norm1(x)
        # 在归一化后的表示上计算多头因果自注意力。
        x = self.att(x)
        # 对注意力输出应用 Dropout。
        x = self.drop_shortcut(x)
        # 将注意力分支与其输入相加，形成第一条残差连接。
        x = x + shortcut

        # 保存前馈子层的残差输入。
        shortcut = x
        # 在前馈网络之前对当前隐藏状态做第二次归一化。
        x = self.norm2(x)
        # 对每个词元位置分别应用前馈网络。
        x = self.ff(x)
        # 对前馈网络输出应用 Dropout。
        x = self.drop_shortcut(x)
        # 将前馈分支与其输入相加，形成第二条残差连接。
        x = x + shortcut

        # 返回完成两个子层更新后的隐藏状态；形状与输入 x 相同。
        return x


# LayerNorm 在指定的特征维度上执行层归一化，并学习缩放与平移参数。
class LayerNorm(nn.Module):
    # 根据嵌入维度创建归一化参数。
    def __init__(self, emb_dim):
        # 初始化 nn.Module 的内部状态。
        super().__init__()
        # eps 是加在方差上的极小正数，避免除以零并提升数值稳定性。
        self.eps = 1e-5
        # scale 是逐特征学习的缩放参数，初始化为全 1。
        self.scale = nn.Parameter(torch.ones(emb_dim))
        # shift 是逐特征学习的平移参数，初始化为全 0。
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    # 对输入张量最后一维的特征做归一化。
    def forward(self, x):
        # 计算每个词元特征向量沿最后一维的均值，并保留该维以便广播。
        mean = x.mean(dim=-1, keepdim=True)
        # 计算最后一维的总体方差（unbiased=False），并保留该维以便广播。
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        # 减去均值并除以标准差，得到零均值、单位尺度的标准化结果。
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        # 对标准化结果应用可学习的逐特征缩放和偏移。
        return self.scale * norm_x + self.shift


# FeedForward 是 Transformer 块中的逐位置前馈网络。
class FeedForward(nn.Module):
    # 根据嵌入维度搭建两层线性变换和中间激活函数。
    def __init__(self, config):
        # 初始化 nn.Module 的内部状态。
        super().__init__()
        # emb_dim 是输入和输出的特征维度。
        emb_dim = config["emb_dim"]
        # layers 按顺序扩展特征、执行 GELU 非线性变换，再投影回原维度。
        self.layers = nn.Sequential(
            # 将特征维度从 emb_dim 扩展为 4 * emb_dim。
            nn.Linear(emb_dim, 4 * emb_dim),
            # 对扩展后的特征应用 GELU 激活函数。
            GELU(),
            # 将特征维度从 4 * emb_dim 投影回 emb_dim。
            nn.Linear(4 * emb_dim, emb_dim),
        )

    # 将输入隐藏状态交给前馈网络；线性层作用于每个词元的最后一维。
    def forward(self, x):
        # 返回前馈网络变换后的张量，批次和序列维度保持不变。
        return self.layers(x)

def generate_text_simple(model, idx, max_new_tokens, context_size):
    # model 是根据上下文预测下一个词元的模型；idx 保存当前批次的词元编号。
    # idx 的形状为 [批次大小, 当前序列长度]；max_new_tokens 是要生成的新词元数量。
    # context_size 是模型每次最多能够使用的上下文长度。
    for _ in range(max_new_tokens):
        # 如果当前序列长于模型支持的上下文长度，只保留末尾 context_size 个词元。
        # 例如模型最多处理 5 个词元而当前序列有 10 个时，仅用最后 5 个词元预测。
        idx_cond = idx[:, -context_size:]

        # 生成阶段不需要计算梯度，关闭梯度记录可以减少内存占用。
        with torch.no_grad():
            # logits 的形状为 [批次大小, 当前上下文长度, 词表大小]。
            logits = model(idx_cond)

        # 只取序列最后一个位置的预测，因为该位置对应下一个词元的分布。
        # 形状从 [批次大小, 当前上下文长度, 词表大小] 变为 [批次大小, 词表大小]。
        logits = logits[:, -1, :]

        # 在词表维度上执行 softmax，将每个候选词元的分数转换为概率。
        # probas 的形状为 [批次大小, 词表大小]，每行对应一个样本的概率分布。
        probas = torch.softmax(logits, dim=-1)

        # 对每个样本选择概率最高的词元编号；这是贪心选择，不是随机采样。
        # keepdim=True 保留词元维度，使 idx_next 的形状为 [批次大小, 1]。
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)

        # 沿序列维度把新词元拼接到原序列末尾，序列长度增加 1。
        idx = torch.cat((idx, idx_next), dim=1)

    # 返回包含原始输入和新生成词元的完整序列编号，形状为
    # [批次大小, 原始序列长度 + max_new_tokens]。
    return idx