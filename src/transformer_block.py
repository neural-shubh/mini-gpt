import torch
import torch.nn as nn
import torch.nn.functional as F

from src.attention import MultiheadAttention
from src.feed_forward import FeedForward

class ResidualNorm(nn.Module):
  def __init__(self, embed_dim):
    super().__init__()

    self.norm = nn.LayerNorm(embed_dim)

  def forward(self, x, sublayer_output):
    x = x + sublayer_output
    x = self.norm(x)

    return x

class GPTDecoderBlock(nn.Module):
  def __init__(self, embed_dim, num_heads, hidden_dim):
    super().__init__()

    self.msa = MultiheadAttention(embed_dim, num_heads)
    self.resnorm = ResidualNorm(embed_dim)
    self.ff = FeedForward(embed_dim, hidden_dim)
    self.resnorm2 = ResidualNorm(embed_dim)

  def forward(self, x):
    seq_len = x.shape[1]
    causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device))
    causal_msa, attention_weights = self.msa(x, causal_mask=True)
    x = self.resnorm(x, causal_msa)
    ff = self.ff(x)
    x = self.resnorm2(x, ff)

    return x