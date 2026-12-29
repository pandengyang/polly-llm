# Inverted Dropout：为什么丢掉后还要放大？

Dropout 是训练神经网络时常用的正则化方法。以概率 \(p\) 随机丢掉某一层的部分单元、权重或特征，但既不能让单元的输出训练时突然变小，也不能让推理时还必须手动减弱其他权重。**Inverted Dropout** 通过在训练时放大保留下来的值，解决了这个问题。

## 先回到最普通的做法

假设某一层有四个值：

\[
h=(1,2,3,4)
\]

丢弃概率设为 \(p=0.5\)，保留概率就是：

\[
q=1-p=0.5
\]

对每个值独立抛一次硬币：正面保留，反面丢弃。假设掷到的掩码是：

\[
m=(1,0,1,0)
\]

最朴素的 Dropout 是直接用掩码相乘：

\[
\tilde h_i=m_i h_i
\]

得到：

\[
(1,0,3,0)
\]

这个结果看起来合理：丢掉的值变成 0。但它有一个问题：保留下来的单元原本是四个，现在只有两个参与计算，输出的平均规模变成了原来的约一半。

例如每个值的保留概率都是 \(0.5\)，那么丢弃后某个值的期望是：

\[
\mathbb E[m_i h_i]=(1-p)h_i=0.5h_i
\]

训练时网络的输出会比不使用 Dropout 时缩小一半。不同轮次抽到的掩码虽然不同，但整体平均上确实存在缩小。

## Inverted Dropout 在哪里“倒置”了？

Inverted Dropout 不只把丢掉的值置 0，还把保留下来的值除以保留概率：

\[
\tilde h_i=\frac{m_i}{q}h_i
\]

其中：

- \(p\) 是丢弃概率；
- \(q=1-p\) 是保留概率；
- \(m_i\sim\mathrm{Bernoulli}(q)\)；
- \(\frac{1}{q}\) 是保留项的放大倍数。

计算一次保留下来的期望：

\[
\mathbb E[\tilde h_i]
=\mathbb E\left[\frac{m_i}{q}h_i\right]
=\frac{h_i}{q}\mathbb E[m_i]
=\frac{h_i}{q}q
=h_i
\]

所以训练时保留项的期望不变，仍然等于原来的值；这就是“Inverted”通常体现出的“训练时放大、推理时不放大”的结构。

回到上面的例子，\(q=0.5\)，保留项乘以：

\[
\frac{1}{q}=2
\]

普通丢弃得到：

\[
(1,0,3,0)
\]

Inverted Dropout 得到：

\[
(2,0,6,0)
\]

丢掉的位置仍然是 0，保留的位置则放大了 2 倍。

## 为什么放大可以让推理时不用改变？

假设原来某个神经元的输出是 \(h_i\)。

- 不使用 Dropout 时，推理和训练都直接使用 \(h_i\)；
- 普通随机丢弃时，训练输出平均是 \(q h_i\)，推理若直接使用 \(h_i\)，数值会比训练时大；
- Inverted Dropout 时，训练期保留项的期望是 \(h_i\)，推理时可以直接使用完整的 \(h_i\)。

因此通常的流程是：

1. **训练时**：随机生成掩码，丢掉部分值，并把保留值除以 \(q\)；
2. **推理时**：关闭 Dropout，保留所有值，不再放大。

实现上：

```python
dropout = torch.nn.Dropout(p=0.5)

dropout.train()
print(dropout(torch.tensor([1.0, 2.0, 3.0, 4.0])))

dropout.eval()
print(dropout(torch.tensor([1.0, 2.0, 3.0, 4.0])))
```

其中：

- `dropout.train()` 时会随机丢弃，并按 \(1/(1-p)\) 缩放保留项；
- `dropout.eval()` 时不会丢弃，也不会缩放；
- 调用 `model.train()` 或 `model.eval()` 会递归切换模型中所有 Dropout 模块的模式。

例如 \(p=0.5\) 时，训练状态可能得到：

```text
[2.0, 0.0, 6.0, 0.0]
```

评估状态则得到：

```text
[1.0, 2.0, 3.0, 4.0]
```

## 直观理解：期望要对齐

Inverted Dropout 的核心不是让某一次前向等于完整网络，而是让“保留后再缩放”的**统计期望**等于完整网络。

以四个值为例，每个值都有：

- 以概率 \(0.5\) 保留；
- 保留后乘以 \(2\)；
- 以概率 \(0.5\) 被丢掉，值变成 \(0\)。

所以某个值的多次可能结果是：

\[
\begin{aligned}
&h_i &&\text{变成 }2h_i\text{，概率 }0.5\\
&h_i &&\text{变成 }0\text{，概率 }0.5
\end{aligned}
\]

平均下来：

\[
0.5\times2h_i+0.5\times0=h_i
\]

虽然每次前向都可能只看到原网络的一部分，但长期平均的规模仍然接近完整网络。

## 放在更大的场景里

假设一层的输出是：

\[
h=(h_1,h_2,h_3)
\]

使用 \(p=0.5\) 后可能得到：

\[
\tilde h=(2h_1,0,2h_3)
\]

保留的两个值变大是为了补偿丢失的两个槽位。如果只置 0，得到：

\[
\tilde h=(h_1,0,h_3)
\]

这时训练期的输出平均规模只有完整输出的一半，后续推理时又不能直接使用，容易造成训练和推理分布不一致。

Inverted Dropout 让训练期和推理期在规模上保持一致，而随机丢弃本身仍然让网络学习到不依赖固定搭档的特征。

## 注意力权重中的 Inverted Dropout

PyTorch 的用法与上面的形式完全一样。先得到 softmax 后的注意力权重：

\[
\alpha_{ij}
\]

再使用：

\[
\tilde\alpha_{ij}=\frac{m_{ij}}{q}\alpha_{ij},
\qquad m_{ij}\sim\mathrm{Bernoulli}(q)
\]

仓库中的 [multi_head_attention.py](/G:/py_workspace/polly-llm/src/polly_llm/multi_head_attention.py:56) 实际执行了：

```python
attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
attn_weights = self.dropout(attn_weights)
```

例如 \(p=0.5\) 时，原始 softmax 权重可能是：

\[
\alpha=(0.5,0.3,0.2)
\]

某次掩码可能是：

\[
m=(1,0,1)
\]

那么倒置 Dropout 后得到：

\[
\tilde\alpha=(1.0,0,0.4)
\]

丢弃后权重和可能不再是 1。这不影响倒置 Dropout 的缩放目标：softmax 负责先得到合法概率分布，Dropout 负责训练时随机丢弃并按期望缩放；推理时关闭 Dropout，又恢复为原始权重分布。

## 总结

普通丢弃：

\[
\tilde h_i=m_i h_i
\]

训练时会把保留值的期望缩小为原来的 \(q\) 倍。

Inverted Dropout：

\[
\tilde h_i=\frac{m_i}{q}h_i
\]

训练时保留值的期望仍然是原值，推理时关闭 Dropout 就能直接使用完整网络。

因此，Inverted Dropout 的好处可以概括为：

- 随机丢掉单元，减少过拟合和特征共适应；
- 保留项除以 \(q=1-p\)，保持训练期和推理期的规模一致；
- 推理时无需额外乘除缩放；
- PyTorch 的 `nn.Dropout(p)` 默认采用这种行为。