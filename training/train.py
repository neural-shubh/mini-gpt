import torch
import torch.nn as nn
import torch.optim

from src.model import GPTModel
from src.model import MiniGPT
from src.loss import GPTLoss

model = MiniGPT(65, 256, 128, 4, 512, 4)
criterion = GPTLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(model, X, Y, criterion, optimizer, epochs):
  model.train()
  X = X.to(device)
  Y = Y.to(device)

  for epoch in range(epochs):
    optimizer.zero_grad()

    output = model(X)
    loss = criterion(output, Y)

    loss.backward()
    optimizer.step()

    avg_loss = loss.item()

    print(f"Epoch: {epoch + 1}, Loss: {avg_loss}")

  return model