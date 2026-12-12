import torch
import torch.nn as nn
import torch.nn.functional as F

class CharacterTokenizer(nn.Module):
  def build_vocab(self, texts):
    self.text = texts
    unique_chars = sorted(set(texts))

    self.stoi = {ch: idx for idx, ch in enumerate(unique_chars)}
    self.itos = {idx: ch for idx, ch in enumerate(unique_chars)}
    self.vocab_size = len(self.stoi)


  def encode(self, text: list[str]):
    return [self.stoi[ch] for ch in text]

  def decode(self, tokens: list[int]):
    ids = tokens
    return "".join(self.itos[idx] for idx in ids)