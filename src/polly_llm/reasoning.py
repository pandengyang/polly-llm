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