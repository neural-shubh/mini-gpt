import torch
import torch.nn as nn

class FeedForward(nn.Module):
  def __init__(self, embed_dim, hidden_dim):
    super().__init__()

    self.layer1 = nn.Linear(embed_dim, hidden_dim)
    self.gelu = nn.GELU()
    self.layer2 = nn.Linear(hidden_dim, embed_dim)

  def forward(self, x):
    x = self.layer1(x)
    x = self.gelu(x)
    x = self.layer2(x)

    return x