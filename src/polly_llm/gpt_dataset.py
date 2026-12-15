import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader


# 定义 GPT 文本数据集；继承 Dataset 后可供 PyTorch DataLoader 按索引读取。
class GPTDataset(Dataset):
    """
    max_length=8、stride=4 且输入共有 100 个词元时，窗口起点为
    0、4、8、……、88，共生成 23 个训练样本。

    input_ids 前几个样本：
        [0, 1, 2, 3, 4, 5, 6, 7]
        [4, 5, 6, 7, 8, 9, 10, 11]
        [8, 9, 10, 11, 12, 13, 14, 15]

    对应的 target_ids 前几个样本：
        [1, 2, 3, 4, 5, 6, 7, 8]
        [5, 6, 7, 8, 9, 10, 11, 12]
        [9, 10, 11, 12, 13, 14, 15, 16]

    最后一个 input_ids 为 [88, 89, 90, 91, 92, 93, 94, 95]，
    对应的 target_ids 为 [89, 90, 91, 92, 93, 94, 95, 96]。
    起点为 92 的窗口会超出范围，因此不会生成该样本。
    """

    # 初始化数据集，并根据文本、分词器及滑动窗口参数构建训练样本。
    def __init__(
        self,
        text,  # 待处理的原始文本，编码后用于生成输入序列和预测目标。
        tokenizer,  # 将文本转换为整数词元编号的分词器对象。
        max_length,  # 每个输入序列包含的词元数，也决定目标序列的长度。
        stride,  # 相邻窗口起点之间移动的词元数，控制样本重叠程度。
    ):
        # 保存每个训练样本的输入词元张量；每个元素对应一个滑动窗口。
        self.input_ids = []
        # 保存与输入逐位置错开一位的目标词元张量，用于训练下一个词元预测。
        self.target_ids = []

        # 将完整文本编码为整数词元编号列表，供后续窗口切分使用。
        token_ids = tokenizer.encode(text)
        # 按 stride 移动窗口；减去 max_length 可确保输入窗口长度完整。
        for index in range(0, len(token_ids) - max_length, stride):
            # 从当前位置截取 max_length 个词元，作为模型输入序列。
            input_chunk = token_ids[index : index + max_length]
            # 将窗口向后偏移一个词元，作为模型要学习预测的目标序列。
            target_chunk = token_ids[index + 1 : index + max_length + 1]
            # 将输入编号列表转换为 PyTorch 张量，并加入输入样本集合。
            self.input_ids.append(torch.tensor(input_chunk))
            # 将目标编号列表转换为 PyTorch 张量，并加入目标样本集合。
            self.target_ids.append(torch.tensor(target_chunk))

    # 返回数据集中的样本数量；输入样本和目标样本一一对应。
    def __len__(self):
        # 以输入样本数量作为数据集长度。
        return len(self.input_ids)

    # 根据给定索引获取一组训练样本，满足 PyTorch Dataset 的读取接口。
    def __getitem__(self, index):
        # 返回同一位置的输入张量和目标张量，供模型训练使用。
        return self.input_ids[index], self.target_ids[index]


# 创建并返回一个可按批次迭代的数据加载器。
def create_dataloader(
    text,  # 需要分词并载入数据集的原始文本。
    batch_size,  # 每个批次包含的样本数。
    max_length,  # 每条输入及目标序列的词元长度。
    stride,  # 数据集滑动窗口每次前进的词元数。
    shuffle,  # 是否在每轮迭代开始前随机打乱样本顺序。
    drop_last,  # 最后一个批次不足 batch_size 时是否丢弃该批次。
    num_workers,  # 用于并行加载数据的子进程数量。
):
    # 获取预定义的 GPT-2 分词器，用于将文本拆解为 GPT-2 词元编号。
    tokenizer = tiktoken.get_encoding("gpt2")
    # 使用文本、分词器和窗口参数构造保存输入/目标样本的数据集。
    dataset = GPTDataset(text, tokenizer, max_length, stride)
    # 将数据集包装为 PyTorch DataLoader，以支持批量读取和可配置的加载行为。
    dataloader = DataLoader(
        dataset,  # 要读取的数据集实例。
        batch_size=batch_size,  # 指定每个批次的样本数量。
        shuffle=shuffle,  # 按调用者设置决定是否打乱样本。
        drop_last=drop_last,  # 按调用者设置决定是否保留不完整的末批。
        num_workers=num_workers,  # 按调用者设置配置并行数据加载进程数。
    )

    # 返回构造好的数据加载器，调用者可通过迭代逐批取得输入和目标张量。
    return dataloader
