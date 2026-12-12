import torch
import torch.nn as nn
import torch.nn.functional as F

class GPTLoss(nn.Module):
  def __init__(self):
    super().__init__()

    self.criterion = nn.CrossEntropyLoss()

  def forward(self, logits, targets):
    batch_size, seq_len, vocab_size = logits.shape

    logits = logits.reshape(batch_size * seq_len, vocab_size)
    targets = targets.reshape(batch_size * seq_len)

    loss = self.criterion(logits, targets)

    return loss