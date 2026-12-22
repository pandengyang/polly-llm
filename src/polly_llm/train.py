import torch

from .loss import calc_loss_batch, calc_loss_loader
from .reasoning import generate_text_simple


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

# 使用训练集迭代优化模型，并定期评估训练/验证损失及生成文本。
def train_model_simple(
    model,  # 待训练的语言模型，负责根据输入词元预测后续词元。
    train_loader,  # 训练数据加载器，按批次提供输入词元和目标词元。
    val_loader,  # 验证数据加载器，用于评估模型的泛化损失。
    optimizer,  # 根据梯度更新模型参数的优化器。
    device,  # 执行计算的设备，例如 CPU 或 CUDA 设备。
    num_epochs,  # 完整遍历训练数据集的轮数。
    eval_freq,  # 每训练多少个批次执行一次训练集和验证集评估。
    eval_iter,  # 每次评估时最多使用的数据批次数。
    start_context,  # 每轮训练后用于生成示例文本的起始字符串。
    tokenizer,  # 将起始文本编码为词元并将生成词元解码为文本的分词器。
):
    # 分别记录评估时的训练损失、验证损失和已处理词元数，便于观察训练进展。
    train_losses, val_losses, track_tokens_seen = [], [], []
    # tokens_seen 累计已用于训练的词元数；global_step 记录训练批次序号，
    # 从 -1 开始是为了让第一个批次更新后编号为 0 并立即触发首次评估。
    tokens_seen, global_step = 0, -1

    # 按指定轮数重复训练；epoch 是当前训练轮次的从零开始索引。
    for epoch in range(num_epochs):
        # 切换到训练模式，使 dropout 等训练专用模块按训练方式工作。
        model.train()

        # 逐批读取训练样本；每批包含模型输入和对应的下一个词元目标。
        for input_batch, target_batch in train_loader:
            # 清除上一个批次遗留的梯度，避免梯度意外累积。
            optimizer.zero_grad()
            # 在当前批次上计算模型预测与目标词元之间的交叉熵损失。
            loss = calc_loss_batch(input_batch, target_batch, model, device)

            # 根据损失对模型参数求梯度，为优化器更新参数提供方向。
            loss.backward()
            # 使用刚计算出的梯度更新模型参数。
            optimizer.step()
            # 累加当前输入批次中的词元总数，用于记录训练进度。
            tokens_seen += input_batch.numel()
            # 完成一个训练批次后递增全局步数。
            global_step += 1

            # 每达到设定的评估间隔就计算训练损失和验证损失。
            if global_step % eval_freq == 0:
                # 在指定数量的训练/验证批次上评估当前模型。
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                # 保存本次训练集损失，形成随训练步数变化的历史记录。
                train_losses.append(train_loss)
                # 保存本次验证集损失，供后续比较模型泛化表现。
                val_losses.append(val_loss)
                # 保存评估时累计处理的词元数，作为损失曲线的横轴数据。
                track_tokens_seen.append(tokens_seen)
                # 打印当前轮次、全局批次步数及训练/验证损失。
                print(
                    f"Ep {epoch + 1} Step {global_step:06d}: "
                    f"Train loss {train_loss:.3f}, "
                    f"Val loss {val_loss:.3f}"
                )

        # 每轮训练结束后，用固定起始文本生成并打印一次样本文本。
        generate_and_print_sample(model, tokenizer, device, start_context)

    # 返回训练损失历史、验证损失历史及对应的已处理词元数历史。
    return train_losses, val_losses, track_tokens_seen

# 在评估模式和无梯度状态下计算训练集与验证集损失。
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    # 切换到评估模式，关闭 dropout 等训练期间使用的随机行为。
    model.eval()

    # 评估只需要前向计算，不需要梯度，可降低内存使用并避免构建计算图。
    with torch.no_grad():
        # 计算最多 eval_iter 个训练批次的平均损失。
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        # 计算最多 eval_iter 个验证批次的平均损失。
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)

    # 评估结束后恢复训练模式，供训练循环继续更新模型参数。
    model.train()

    # 返回训练损失和验证损失，供训练循环记录或显示。
    return train_loss, val_loss

# 使用起始文本生成一段样本文本，并将其打印出来观察训练效果。
def generate_and_print_sample(model, tokenizer, device, start_context):
    # 生成示例时使用评估模式，避免 dropout 影响输出的一致性。
    model.eval()

    # 从位置嵌入矩阵的长度读取模型可接收的最大上下文长度。
    context_size = model.pos_emb.weight.shape[0]
    # 将起始字符串编码成批次张量，并移动到模型所在设备。
    encoded = encode_text_to_token_ids(start_context, tokenizer).to(device)
    # 生成阶段不需要计算梯度，因此关闭自动梯度记录。
    with torch.no_grad():
        # 从起始词元开始贪心生成 50 个新词元。
        token_ids = generate_text_simple(
            model=model,
            token_ids=encoded,
            max_new_tokens=50,
            context_size=context_size,
        )

    # 将生成的词元编号解码回可读文本。
    decoded_text = decode_token_ids_to_text(token_ids, tokenizer)
    # 将换行符替换为空格后打印，避免样本文本占据多行输出。
    print(decoded_text.replace("\n", " "))

    # 恢复训练模式，使调用方后续训练时模型状态正确。
    model.train()