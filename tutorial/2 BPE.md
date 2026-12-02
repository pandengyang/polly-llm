# 2 BPE

**BPE（Byte Pair Encoding）** 是一种生产级的分词算法，其核心算法如下：

1. 先把文本拆成**最小单位**。
2. 反复统计：**哪两个相邻符号一起出现得最多**，就把它们合并成一个新符号，加入词表。
3. 合并若干轮后，词表里既有常见整词（如 `hello`），也有常见词缀/子词（如 `ing`、`tion`），还有单字符。

训练语料如下：

```text
The North Wind and the Sun were disputing which was the stronger, when a traveler came along wrapped in a warm cloak.
```

先按字符拆开，空格、逗号、句号也各算一个符号。拆分后的最小单位如下：

```text
["T", "h", "e", " ", "N", "o", "r", "t", "h", " ", "W", "i", "n", "d", " ", "a", "n", "d", " ", "t", "h", "e", " ", "S", "u", "n", " ", "w", "e", "r", "e", " ", "d", "i", "s", "p", "u", "t", "i", "n", "g", " ", "w", "h", "i", "c", "h", " ", "w", "a", "s", " ", "t", "h", "e", " ", "s", "t", "r", "o", "n", "g", "e", "r", ",", " ", "w", "h", "e", "n", " ", "a", " ", "t", "r", "a", "v", "e", "l", "e", "r", " ", "c", "a", "m", "e", " ", "a", "l", "o", "n", "g", " ", "w", "r", "a", "p", "p", "e", "d", " ", "i", "n", " ", "a", " ", "w", "a", "r", "m", " ", "c", "l", "o", "a", "k", "."]
```

共 117 个符号。相邻一对里，出现最多的是「空格 + `w`」，共 6 次（`were`、`which`、`was`、`when`、`wrapped`、`warm`），合并为 ` w`。下一次最多的是 `e` 紧挨着空格，共 5 次，合并为 `e `。

继续合并，会得到 `in`、`er`、`the ` 等。`the` 在句中多次出现，往往能合成接近整词的符号；`disputing`、`wrapped`、`traveler` 里的 `in`、`er` 则作为子词留下来。

编码词汇表中没有的新词时，可将新词拆成已有片段。例如：词汇表中没有 `strongest`，但有 `strong`、`est`，可将 `strongest` 拆成 `strong`、`est` 两个片段，而不是变成 `<|unk|>`：

```text
strongest → ["strong", "est"]
```

这就是 BPE 相对「整词词表」的优势：**用有限词表覆盖开放词汇**，罕见词拆成子词，常见词尽量保持完整。