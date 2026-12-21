## 张量

张量（tensor）是 PyTorch 表示和计算数据的基本对象。可以把它理解为一个多维数值数组：单个数、一维列表、二维表格以及更高维的数据都可以表示为张量。

张量的 `shape`（形状）记录每个维度的长度，`ndim` 表示维度的数量：

```python
import torch

scalar = torch.tensor(5)
vector = torch.tensor([1, 2, 3])
matrix = torch.tensor([[1, 2, 3], [4, 5, 6]])
volume = torch.zeros(2, 3, 4)

for name, value in (
    ("scalar", scalar),
    ("vector", vector),
    ("matrix", matrix),
    ("volume", volume),
):
    print(name, "shape:", value.shape, "ndim:", value.ndim)
```

输出：

```text
scalar shape: torch.Size([]) ndim: 0
vector shape: torch.Size([3]) ndim: 1
matrix shape: torch.Size([2, 3]) ndim: 2
volume shape: torch.Size([2, 3, 4]) ndim: 3
```

因此，标量是 0 维张量，向量是 1 维张量，矩阵是 2 维张量；更高维的张量可以表示更复杂的数据。张量还具有数据类型（`dtype`）和设备（`device`）等属性，分别描述元素的数值类型以及张量所在的计算设备。每个维度代表什么含义由具体数据和程序决定。

## ones

`torch.ones` 用于创建指定形状、所有元素都等于 `1` 的张量。下面创建一个 `4×6` 的矩阵：

```python
import torch

x = torch.ones(4, 6)
print(x)
# tensor([[1., 1., 1., 1., 1., 1.],
#         [1., 1., 1., 1., 1., 1.],
#         [1., 1., 1., 1., 1., 1.],
#         [1., 1., 1., 1., 1., 1.]])
```

## triu/tril

`torch.triu` 和 `torch.tril` 都会把矩阵的一部分元素设为 `0`：

- `torch.triu` 保留主对角线及其上方的元素，把下方元素设为 `0`。
- `torch.tril` 保留主对角线及其下方的元素，把上方元素设为 `0`。

下面用一个 `4×6` 矩阵演示。矩阵不是方阵也可以直接使用这两个函数：

```python
x = torch.arange(1, 25).reshape(4, 6)
print(x)
# tensor([[ 1,  2,  3,  4,  5,  6],
#         [ 7,  8,  9, 10, 11, 12],
#         [13, 14, 15, 16, 17, 18],
#         [19, 20, 21, 22, 23, 24]])
```

不传 `diagonal` 时默认值为 `0`，也就是以主对角线为边界：

```python
print(torch.triu(x))
# tensor([[ 1,  2,  3,  4,  5,  6],
#         [ 0,  8,  9, 10, 11, 12],
#         [ 0,  0, 15, 16, 17, 18],
#         [ 0,  0,  0, 22, 23, 24]])

print(torch.tril(x))
# tensor([[ 1,  0,  0,  0,  0,  0],
#         [ 7,  8,  0,  0,  0,  0],
#         [13, 14, 15,  0,  0,  0],
#         [19, 20, 21, 22,  0,  0]])
```

### `diagonal` 参数

`diagonal` 用整数指定边界相对主对角线的偏移量。设行索引为 `r`、列索引为 `c`：

- 主对角线满足 `c - r = 0`。
- 偏移为 `k` 的对角线满足 `c - r = k`。
- `k` 为正数时，边界向主对角线右上方偏移；`k` 为负数时，向左下方偏移。

因此，`torch.triu(x, diagonal=k)` 保留 `c - r >= k` 的元素；`torch.tril(x, diagonal=k)` 保留 `c - r <= k` 的元素。下面分别看 `diagonal=-2、0、2` 的结果。

#### `torch.triu`

```python
print(torch.triu(x, diagonal=-2))
# tensor([[ 1,  2,  3,  4,  5,  6],
#         [ 7,  8,  9, 10, 11, 12],
#         [13, 14, 15, 16, 17, 18],
#         [ 0, 20, 21, 22, 23, 24]])

print(torch.triu(x, diagonal=0))
# tensor([[ 1,  2,  3,  4,  5,  6],
#         [ 0,  8,  9, 10, 11, 12],
#         [ 0,  0, 15, 16, 17, 18],
#         [ 0,  0,  0, 22, 23, 24]])

print(torch.triu(x, diagonal=2))
# tensor([[ 0,  0,  3,  4,  5,  6],
#         [ 0,  0,  0, 10, 11, 12],
#         [ 0,  0,  0,  0, 17, 18],
#         [ 0,  0,  0,  0,  0, 24]])
```

#### `torch.tril`

```python
print(torch.tril(x, diagonal=-2))
# tensor([[ 0,  0,  0,  0,  0,  0],
#         [ 0,  0,  0,  0,  0,  0],
#         [13,  0,  0,  0,  0,  0],
#         [19, 20,  0,  0,  0,  0]])

print(torch.tril(x, diagonal=0))
# tensor([[ 1,  0,  0,  0,  0,  0],
#         [ 7,  8,  0,  0,  0,  0],
#         [13, 14, 15,  0,  0,  0],
#         [19, 20, 21, 22,  0,  0]])

print(torch.tril(x, diagonal=2))
# tensor([[ 1,  2,  3,  0,  0,  0],
#         [ 7,  8,  9, 10,  0,  0],
#         [13, 14, 15, 16, 17,  0],
#         [19, 20, 21, 22, 23, 24]])
```

对 `4×6` 这样的矩形矩阵，PyTorch 仍从左上角 `(0, 0)` 定义主对角线，沿着 `c - r = 0` 延伸到矩阵边界；不会自动把对角线居中，也不需要因为矩阵不是方阵而特殊处理。`diagonal` 只是将这条边界平行移动：例如 `diagonal=2` 对应 `(0, 2)、(1, 3)、(2, 4)、(3, 5)`。

## transpose

`Tensor.transpose(dim0, dim1)` 用于交换张量的两个维度。维度编号从 `0` 开始；对二维矩阵来说，交换第 `0`、第 `1` 维就是行列互换：

```python
import torch

x = torch.arange(1, 7).reshape(2, 3)
print(x)
# tensor([[1, 2, 3],
#         [4, 5, 6]])

y = x.transpose(0, 1)
print(y)
# tensor([[1, 4],
#         [2, 5],
#         [3, 6]])
print(y.shape)
# torch.Size([3, 2])
```

对于高维张量，`transpose` 仍然只交换指定的两个维度，其他维度保持原位。例如，形状为 `[批次, 词元, 特征]` 的张量交换第 `1`、第 `2` 维后，形状会变为 `[批次, 特征, 词元]`：

```python
x = torch.zeros(2, 3, 4)
y = x.transpose(1, 2)
print(y.shape)
# torch.Size([2, 4, 3])
```

多头注意力中常见的 `keys.transpose(1, 2)`，就是把形状从 `[批次, 词元, 注意力头, 头维度]` 调整为 `[批次, 注意力头, 词元, 头维度]`，方便后续按注意力头进行计算。

转置后的张量可能不是连续存储的。如果后续调用 `.view()` 遇到内存连续性问题，可以先调用 `.contiguous()` 再 `view()`：

```python
x = torch.zeros(2, 3, 4)
y = x.transpose(1, 2).contiguous()
z = y.view(2, 12)
```

## view

`Tensor.view()` 用来改变张量的形状，但不改变元素的排列顺序，也不增减元素。新形状各维度的乘积必须等于原张量的元素总数。

```python
x = torch.arange(1, 7).reshape(2, 3)
print(x)
# tensor([[1, 2, 3],
#         [4, 5, 6]])

print(x.view(3, 2))
# tensor([[1, 2],
#         [3, 4],
#         [5, 6]])
```

注意，`view(3, 2)` 是按原有元素顺序重新分组，不是交换行和列。若要交换行列，可调用 `x.transpose(0, 1)`：

```python
print(x.transpose(0, 1))
# tensor([[1, 4],
#         [2, 5],
#         [3, 6]])
```

形状参数中可以有一个维度写成 `-1`，让 PyTorch 根据元素总数自动推导该维度：

```python
x = torch.arange(1, 13)
print(x.view(2, -1))
# tensor([[ 1,  2,  3,  4,  5,  6],
#         [ 7,  8,  9, 10, 11, 12]])
```

`view()` 在可行时返回与原张量共享数据的视图，不会复制元素。它要求张量当前的内存布局与目标形状兼容；例如，`transpose` 后的张量可能不满足条件：

```python
x = torch.arange(1, 13).reshape(3, 4)
y = x.transpose(0, 1)
# y.view(12)  # 此处的转置结果不满足 view 的内存布局要求
z = y.contiguous().view(12)
print(z)
# tensor([ 1,  5,  9,  2,  6, 10,  3,  7, 11,  4,  8, 12])
```

多头注意力中，`view` 也常用于把特征维拆分成多个注意力头，例如将 `[批次, 词元, 特征维度]` 调整为 `[批次, 词元, 注意力头数, 每个头的维度]`；这要求特征维度能被头数整除。

## flatten

`Tensor.flatten(start_dim=0, end_dim=-1)` 用于把指定范围内的维度展平为一个维度，不增减张量中的元素。参数 `start_dim` 和 `end_dim` 分别指定展平的起始和结束维度，维度编号从 `0` 开始；省略参数时会展平全部维度：

```python
import torch

x = torch.arange(1, 13).reshape(2, 2, 3)
print(x)
# tensor([[[ 1,  2,  3],
#          [ 4,  5,  6]],
#
#         [[ 7,  8,  9],
#          [10, 11, 12]]])
print(x.shape)
# torch.Size([2, 2, 3])

print(x.flatten())
# tensor([ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12])
print(x.flatten().shape)
# torch.Size([12])
```

展平时，元素仍按照原张量的逻辑顺序排列；上面的四个二维分片依次为：

```text
[1, 2, 3]
[4, 5, 6]
[7, 8,  9]
[10, 11, 12]
```

若只想展平后两维并保留第 `0` 维，可以指定 `start_dim=1`：

```python
y = x.flatten(start_dim=1)
print(y)
# tensor([[ 1,  2,  3,  4,  5,  6],
#         [ 7,  8,  9, 10, 11, 12]])
print(y.shape)
# torch.Size([2, 6])
```

也可以把第 `0` 维和第 `1` 维合并，此时指定 `start_dim=0, end_dim=1`：

```python
z = x.flatten(start_dim=0, end_dim=1)
print(z)
# tensor([[ 1,  2,  3],
#         [ 4,  5,  6],
#         [ 7,  8,  9],
#         [10, 11, 12]])
print(z.shape)
# torch.Size([4, 3])
```

这里原来的形状是 `[2, 2, 3]`，展平后第 `0` 维和第 `1` 维合并为长度 `2×2=4`，第 `2` 维保留为 `3`。

这里原来的形状是 `[2, 2, 3]`，展平后第 `1` 维和第 `2` 维合并为长度 `2×3=6`，第 `0` 维仍然保留为 `2`。这种用法常用于深度学习中的批次数据：若形状为 `[批次, 通道, 高度, 宽度]`，可以保留批次维，只展平后面的三个维度：

```python
x = torch.zeros(4, 3, 32, 32)
y = x.flatten(start_dim=1)
print(y.shape)
# torch.Size([4, 3072])
```

还可以使用负数索引指定维度。例如下面只展平第 `1` 维到最后一维，效果与 `flatten(start_dim=1, end_dim=-1)` 相同：

```python
y = x.flatten(start_dim=1, end_dim=-1)
print(y.shape)
# torch.Size([4, 3072])
```

PyTorch 也提供函数形式 `torch.flatten(input, start_dim=0, end_dim=-1)`：

```python
y = torch.flatten(x, start_dim=1)
print(y.shape)
# torch.Size([4, 3072])
```

`flatten()` 的作用和指定范围后的 `reshape()` 或 `view()` 类似，但语法更适合只展平特定维度。若只展平全部维度，也可以写成 `x.reshape(-1)`。不过 `view()` 对张量的内存连续性有额外限制，`flatten()` 会根据需要处理张量布局，因此更适合直接表达展平意图。
