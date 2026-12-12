import torch
from src.transformer_block import GPTDecoderBlock


block = GPTDecoderBlock(128, 4, 512)
x = torch.randn(2, 10, 128)
output = block(x)
print(output.shape)