import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Time Embedding
# ============================================================


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        self.dim = dim

        self.proj = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t):

        half = self.dim // 2

        device = t.device

        emb = math.log(10000) / (half - 1)

        emb = torch.exp(
            torch.arange(half, device=device) * -emb
        )

        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)

        emb = torch.cat(
            [emb.sin(), emb.cos()],
            dim=-1,
        )

        return self.proj(emb)


# ============================================================
# Feed Forward
# ============================================================


class FeedForward(nn.Module):
    def __init__(self, dim, dropout=0.0):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# Multi Head Attention
# ============================================================


class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        dim,
        heads,
        dropout=0.0,
    ):

        super().__init__()

        self.heads = heads
        self.head_dim = dim // heads

        assert (
            dim % heads == 0
        ), "embed_dim must divide num_heads"

        self.qkv = nn.Linear(
            dim,
            dim * 3,
        )

        self.out = nn.Linear(
            dim,
            dim,
        )

        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x):

        B, L, D = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            B,
            L,
            3,
            self.heads,
            self.head_dim,
        )

        qkv = qkv.permute(
            2,
            0,
            3,
            1,
            4,
        )

        q, k, v = qkv

        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        attn = scores.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = attn @ v

        out = out.transpose(
            1,
            2,
        ).reshape(B, L, D)

        return self.resid_drop(self.out(out))


# ============================================================
# Transformer Block
# ============================================================


class TransformerBlock(nn.Module):

    def __init__(
        self,
        dim,
        heads,
        dropout=0.0,
    ):

        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(
            dim,
            heads,
            dropout=dropout,
        )

        self.norm2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, dropout=dropout)

    def forward(self, x):

        x = x + self.attn(
            self.norm1(x)
        )

        x = x + self.ff(
            self.norm2(x)
        )

        return x


# ============================================================
# Diffusion Transformer
# ============================================================


class DiffusionTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        seq_len,
        embed_dim,
        num_heads,
        num_layers,
        dropout=0.0,
    ):

        super().__init__()

        self.embed = nn.Embedding(
            vocab_size,
            embed_dim,
        )

        self.position = nn.Embedding(
            seq_len,
            embed_dim,
        )

        self.time = TimeEmbedding(
            embed_dim,
        )

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim,
                    num_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.norm = nn.LayerNorm(
            embed_dim,
        )

        self.head = nn.Linear(
            embed_dim,
            embed_dim,
        )

    # --------------------------------------------

    def embed_tokens(
        self,
        ids,
    ):

        B, L = ids.shape

        pos = torch.arange(
            L,
            device=ids.device,
        )

        x = self.embed(ids)

        x = x + self.position(pos)

        return x

    # --------------------------------------------

    def forward(
        self,
        noisy_embeddings,
        t,
    ):

        time = self.time(t)

        time = time.unsqueeze(1)

        x = noisy_embeddings + time

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        return self.head(x)