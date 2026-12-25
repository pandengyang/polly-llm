import torch


def generate_text_simple(
    model,
    token_ids,
    max_new_tokens,
    context_size,
    temperature=None,
    top_k=None,
):
    # model 是一个根据当前上下文预测下一个词元的语言模型。
    # token_ids 保存本批次的词元编号，形状通常为 [批次大小, 当前序列长度]。
    # max_new_tokens 指定循环中最多生成多少个新词元。
    # context_size 是模型每次可以接收的最长上下文长度。
    # temperature 是温度；不为 None 时用 logits / temperature 缩放概率分布。
    # top_k 是 Top-K 采样保留的词元数；不为 None 时只在前 top_k 个词元里采样。
    if temperature is not None and temperature <= 0:
        raise ValueError("温度必须大于 0")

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

        # 若指定了 top_k，只保留 logits 最大的 top_k 个词元，
        # 其余词元的 logits 置为负无穷，使它们在 softmax 后概率为 0。
        if top_k is not None:
            top_logits, top_indices = torch.topk(logits, top_k, dim=-1)
            filtered_logits = torch.full_like(logits, float("-inf"))
            filtered_logits.scatter_(dim=-1, index=top_indices, src=top_logits)
            logits = filtered_logits

        # 若指定了温度，在 softmax 之前对 logits 做温度缩放：
        # 温度大于 1 时分布变平，温度小于 1 时分布变尖。
        if temperature is not None:
            logits = logits / temperature

        # 原来的贪心选择（argmax）保留注释，便于与概率采样对比。
        # probabilities = torch.softmax(logits, dim=-1)
        # next_token_ids = torch.argmax(probabilities, dim=-1, keepdim=True)

        # 在词表维度上执行 softmax，将原始分数转换为概率。
        # 每个批次样本的概率之和都等于 1。
        probabilities = torch.softmax(logits, dim=-1)

        # 按概率随机采样下一个词元编号。
        # num_samples=1 会保留词元维度，使生成结果的形状为 [批次大小, 1]。
        next_token_ids = torch.multinomial(probabilities, num_samples=1)

        # 将本轮选出的词元编号拼接到原序列末尾，序列长度因此增加 1。
        token_ids = torch.cat((token_ids, next_token_ids), dim=1)

    # 返回包含输入词元和所有新生成词元的完整序列。
    return token_ids