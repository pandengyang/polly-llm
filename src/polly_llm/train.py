import torch


def generate_text_simple(model, token_ids, max_new_tokens, context_size):
    # model 是一个根据当前上下文预测下一个词元的语言模型。
    # token_ids 保存本批次的词元编号，形状通常为 [批次大小, 当前序列长度]。
    # max_new_tokens 指定循环中最多生成多少个新词元。
    # context_size 是模型每次可以接收的最长上下文长度。
    for _ in range(max_new_tokens):
        # 如果当前序列超过模型支持的上下文长度，只保留序列末尾的
        # context_size 个词元作为本次预测的输入。
        context_token_ids = token_ids[:, -context_size:]

        # 文本生成阶段不需要反向传播，因此关闭梯度计算可以减少内存占用。
        with torch.no_grad():
            logits = model(context_token_ids)

        # 模型会为序列中的每个位置生成词表上的原始预测分数。
        # 这里只取最后一个位置的分数，因为它对应于下一个词元的预测。
        # logits 的形状由 [批次大小, 上下文长度, 词表大小] 变为
        # [批次大小, 词表大小]。
        logits = logits[:, -1, :]

        # 在词表维度上执行 softmax，将原始分数转换为每个词元的概率。
        # 每个批次样本的概率之和都等于 1。
        probabilities = torch.softmax(logits, dim=-1)

        # 对每个批次样本选择概率最高的词元编号。
        # keepdim=True 会保留词元维度，使生成结果的形状为 [批次大小, 1]。
        next_token_ids = torch.argmax(probabilities, dim=-1, keepdim=True)

        # 将本轮选出的词元编号拼接到原序列末尾，序列长度因此增加 1。
        token_ids = torch.cat((token_ids, next_token_ids), dim=1)

    # 返回包含输入词元和所有新生成词元的完整序列。
    return token_ids


def encode_text_to_token_ids(text, tokenizer):
    # 将文本编码为词元编号；允许把结束文本标记作为普通输入内容处理。
    token_ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    # 在词元序列前增加批次维度，返回形状为 [1, 序列长度] 的模型输入张量。
    token_ids_tensor = torch.tensor(token_ids).unsqueeze(0)

    return token_ids_tensor


def decode_token_ids_to_text(token_ids, tokenizer):
    # 输入通常为 [1, 序列长度]；移除单条样本的批次维度，得到一维词元序列。
    flattened_token_ids = token_ids.squeeze(0)

    # 将词元编号转换为 Python 列表，再由分词器还原为可读文本。
    return tokenizer.decode(flattened_token_ids.tolist())


def calc_loss_batch(input_batch, target_batch, model, device):
    # 将输入和目标移动到指定设备，确保它们与模型在同一设备上计算。
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    # 模型输出每个位置对整个词表的预测分数，形状为
    # [批次大小, 序列长度, 词表大小]；目标形状为 [批次大小, 序列长度]。
    logits = model(input_batch)

    # 将批次维和序列维合并，使每个词元位置成为一个分类样本；
    # 交叉熵接收形状为 [样本数, 词表大小] 的分数和 [样本数] 的目标编号。
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten()
    )

    # 返回当前批次的平均交叉熵损失张量。
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    # 累加实际处理批次的损失标量。
    total_loss = 0

    # 空数据集没有可计算的平均损失，用 NaN 表示该结果未定义。
    if len(data_loader) == 0:
        return float("nan")

    # 未指定批次数时处理完整个数据加载器。
    elif num_batches is None:
        num_batches = len(data_loader)

    # 指定批次数时，不超过数据加载器实际提供的批次数。
    else:
        num_batches = min(num_batches, len(data_loader))

    # 按批次计算损失；达到指定数量后提前停止遍历。
    for batch_index, (input_batch, target_batch) in enumerate(data_loader):
        if batch_index < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            # 转为 Python 数值后累加，避免保留计算图。
            total_loss += loss.item()

        else:
            break

    # 返回所处理批次损失的算术平均值，各批次权重相同。
    return total_loss / num_batches
