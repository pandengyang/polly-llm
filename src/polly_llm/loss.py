import torch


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