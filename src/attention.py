import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

        self.output_projection = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, causal_mask=False, padding_mask=None):
        batch_size, seq_len = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.reshape(batch_size, seq_len, self.num_heads, self.embed_dim)
        K = K.reshape(batch_size, seq_len, self.num_heads, self.embed_dim)
        V = V.reshape(batch_size, seq_len, self.num_heads, self.embed_dim)

        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        if causal_mask:
            causal = torch.tril(
                torch.ones(seq_len, seq_len, device=x.device)
            ).bool()

        if padding_mask:
            scores = scores.masked_fill(~padding_mask[:, None, None, :].bool(), float("-inf"))

        attention_weights = F.softmax(scores, dim=-1)
        attention_output = torch.matmul(attention_weights, V)

        concatenate_heads = attention_output.transpose(1, 2).contiguous()
        concatenate_heads = concatenate_heads.reshape(batch_size, seq_len, self.embed_dim)

        output = self.output_projection(concatenate_heads)

        return output


class MaskedSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer("mask", mask.view(1, max_seq_len, max_seq_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv_proj(x).split(C, dim=-1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(C)
        scores = scores.masked_fill(self.mask[:, :T, :T] == 0, float("-inf"))
        attn_weights = self.dropout(F.softmax(scores, dim=-1))
        return attn_weights @ v