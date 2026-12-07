import os

import torch
import torch.nn as nn

from .gelu import GELU


class DummyGPTModel(nn.Module):
    def __init__(self):
        super().__init__()

        vocab_size = int(os.environ["VOCAB_SIZE"])
        context_length = int(os.environ["CONTEXT_LENGTH"])
        embedding_dim = int(os.environ["EMBEDDING_DIM"])

        self.tok_emb = nn.Embedding(vocab_size, embedding_dim)
        self.pos_emb = nn.Embedding(context_length, embedding_dim)
        self.drop_emb = nn.Dropout(float(os.environ["DROPOUT"]))
        self.trf_blocks = nn.Sequential(
            *[DummyTransformerBlock() for _ in range(int(os.environ["NUM_LAYERS"]))]
        )
        self.final_norm = LayerNorm(embedding_dim)
        self.out_head = nn.Linear(embedding_dim, vocab_size, bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)

        return logits


class DummyTransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        embedding_dim = int(os.environ["EMBEDDING_DIM"])
        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            GELU(),
            nn.Linear(4 * embedding_dim, embedding_dim),
        )

    def forward(self, x):
        return self.layers(x)
