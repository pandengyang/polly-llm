# `device` 是什么？

在 `calc_loss_batch(input_batch, target_batch, model, device)` 中，`device` 指定张量和模型在哪种计算设备上运行。函数会把 `input_batch` 和 `target_batch` 移到这个设备上，再执行模型计算和损失计算：

```python
input_batch = input_batch.to(device)
target_batch = target_batch.to(device)
```

模型也必须在同一个设备上，否则模型参数与输入张量所在设备不一致时，计算会报错。因此，调用损失函数前通常也要执行 `model.to(device)`。

## 常见取值

`device` 可以是设备字符串，也可以是 `torch.device` 对象。常见设备如下：

| 取值 | 说明 |
| --- | --- |
| `"cpu"` | 使用 CPU；通常都可用，但训练速度可能较慢。 |
| `"cuda"` | 使用当前默认的 NVIDIA CUDA GPU。 |
| `"cuda:0"` | 使用编号为 0 的 CUDA GPU；`"cuda:1"` 则使用编号为 1 的 GPU。 |
| `"mps"` | 在支持 MPS 的 macOS 和 PyTorch 环境中使用 Apple GPU。 |

例如，字符串和 `torch.device` 对象都可以传入：

```python
device = "cpu"
# 等价写法：device = torch.device("cpu")
```

使用 CUDA 前可以检查当前 PyTorch 是否能访问 CUDA：

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
```

之后将同一个 `device` 传给损失函数：

```python
loss = calc_loss_batch(input_batch, target_batch, model, device)
```

CPU 通常可作为默认回退选项。CUDA、MPS 等加速设备是否可用，取决于操作系统、硬件和安装的 PyTorch 版本；可用设备不应仅根据设备名称推断。