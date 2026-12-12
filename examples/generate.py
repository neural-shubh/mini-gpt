import torch

def generate(model, idx, max_new_tokens):
  model.eval()

  with torch.no_grad():
    for _ in range(max_new_tokens):
      idx = idx[:, -256:]

      logits = model(idx)

      logits = logits[:, -1, :]

      probs = torch.softmax(logits, dim=-1)

      next_token = torch.multinomial(probs, num_samples=1)

      idx = torch.cat((idx, next_token), dim=1)

  return idx