# 3 tiktoken

分词器的实现涉及两个主要阶段：

1. 训练阶段：在语料上训练或构建分词规则，得到词表与合并规则；
2. 使用阶段：加载已有规则，将文本编码为 token ID，或将 token ID 解码为文本。

OpenAI 开源的 **tiktoken** 是一个侧重**高效编码/解码**的分词库，内置多种与 GPT 系列对应的分词器。其安装方法如下：

```bash
pip install tiktoken
```

使用方法如下：

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")  # GPT-3.5 / GPT-4 常用

text = "Hello, world! Hello, LLM."
ids = enc.encode(text)
print(ids)
# [9906, 11, 1917, 0, 22691, 11, 445, 11237, 13]

print(enc.decode(ids))
# Hello, world! Hello, LLM.

for i in ids:
    print(i, repr(enc.decode([i])))
# 9906 'Hello'
# 11 ','
# 1917 ' world'
# 0 '!'
# 22691 ' Hello'
# 11 ','
# 445 ' L'
# 11237 'LM'
# 13 '.'
```

上面的示例调用 `get_encoding`，按编码方案的名字取分词器（`"cl100k_base"` 就是这套词表和合并规则的名称）。也可以按模型名取分词器：

```python
enc = tiktoken.encoding_for_model("gpt-4o")
```

训练分词器时，语料里的中文不一定是同一种编码：有的文件是 UTF-8，有的是 GBK，有的是 GB2312。同一句「你好」，这三种编码写下的字节并不相同。字节级 BPE 不按这些编码分别统计，而是先把全部文本转换成 UTF-8，之后只在 UTF-8 字节上做合并。

BPE 把语料的 UTF-8 字节串拆成单个字节（共 256 种），当作最初的符号。然后和前面的字符级例子一样：哪两个相邻字节一起出现得最多，就把它们合并成一个新符号，反复做。256 个单字节都在最初的词表里，所以任意已经转成 UTF-8 的文本都能编码。

一个汉字在 UTF-8 里通常占 3 个字节。常见字的那几个字节经常挨在一起，往往被合并成一个词元，看起来像「按字」甚至「按词」。合并的单位始终是字节，不是汉语词典里的词。

合并按出现次数切，切点可以落在一个汉字的字节中间。于是单个词元拿到的那几个字节，单独看很可能不是一段合法的 UTF-8——例如只含某个汉字三个字节里的前两个。把这一个词元单独解码，会看到乱码感的碎片；把一句里所有词元的字节按顺序拼回去，再按 UTF-8 解码，原文才能还原。

用代码看这个现象：

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

def show(s):
    ids = enc.encode(s)
    print(s, "→", ids, "token数:", len(ids))
    for i in ids:
        print("   ", i, repr(enc.decode([i])))

show("你好")
# 你好 → [57668, 53901] token数: 2
#     57668 '你'
#     53901 '好'
show("你好世界")
# 你好世界 → [57668, 53901, 3574, 244, 98220] token数: 5
#     57668 '你'
#     53901 '好'
#     3574 '�'
#     244 '�'
#     98220 '界'
show("龘")
# 龘 → [84012, 246] token数: 2
#     84012 '�'
#     246 '�'
show("Hello你好")
# Hello你好 → [9906, 57668, 53901] token数: 3
#     9906 'Hello'
#     57668 '你'
#     53901 '好'
```
