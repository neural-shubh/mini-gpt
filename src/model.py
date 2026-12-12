import torch
import torch.nn as nn
import torch.nn.functional as F

from src.embdeddings import GPTEmbedding
from src.transformer_block import GPTDecoderBlock

class GPTModel(nn.Module):
  def __init__(self, vocab_size, max_len, embed_dim,
               num_heads, hidden_dim, num_layers):
    super().__init__()

    self.embed = GPTEmbedding(vocab_size, max_len, embed_dim)
    self.blocks = nn.ModuleList([GPTDecoderBlock(embed_dim, num_heads, hidden_dim) for _ in range(num_layers)])

  def forward(self, x):
    x = self.embed(x)

    for block in self.blocks:
      x = block(x)

    return x


class LMHead(nn.Module):
  def __init__(self, embed_dim, vocab_size):
    super().__init__()
    self.head = nn.Linear(embed_dim, vocab_size)

  def forward(self, x):
    x = self.head(x)

    return x


class MiniGPT(nn.Module):
  def __init__(self, vocab_size, max_len, embed_dim,
               num_heads, hidden_dim, num_layers):
    super().__init__()

    self.gpt = GPTModel(vocab_size, max_len, embed_dim, num_heads, hidden_dim, num_layers)
    self.lm_head = LMHead(embed_dim, vocab_size)

  def forward(self, x):
    x = self.gpt(x)
    logits = self.lm_head(x)

    return logits