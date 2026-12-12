import torch
import torch.nn as nn

class TokenEmbedding(nn.Module):
  def __init__(self, vocab_size, embed_dim):
    super().__init__()

    self.embed = nn.Embedding(vocab_size, embed_dim)

  def forward(self, x):
    x = self.embed(x)

    return x


class PositionalEmbedding(nn.Module):
  def __init__(self, max_len, embed_dim):
    super().__init__()

    self.pos_embed = nn.Embedding(max_len, embed_dim)

  def forward(self, x):
    batch_size, seq_len = x.shape
    positional_indices = torch.arange(0, seq_len)
    x = self.pos_embed(positional_indices)

    return x


class GPTEmbedding(nn.Module):
  def __init__(self, vocab_size, max_len, embed_dim):
    super().__init__()

    self.token_embed = TokenEmbedding(vocab_size, embed_dim)
    self.pos_embed = PositionalEmbedding(max_len, embed_dim)

  def forward(self, x):
    token_embed = self.token_embed(x)
    pos_embed = self.pos_embed(x)
    x = token_embed + pos_embed

    return x

