import torch
from src.embdeddings import TokenEmbedding, PositionalEmbedding, GPTEmbedding

embedding = TokenEmbedding(vocab_size=65, embed_dim=128)
x = torch.randint(0, 65, (2, 10))
output1 = embedding(x)
print(output1.shape)


pos_embedding = PositionalEmbedding(max_len=256, embed_dim=128)
x = torch.randint(0, 65, (2, 10))
output2 = pos_embedding(x)
print(output2.shape)


tokens = torch.randint(0, 65, (2, 10))
embedding = GPTEmbedding(65, 256, 128)
output3 = embedding(tokens)
print(output3.shape)