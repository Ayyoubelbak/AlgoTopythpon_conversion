from model import CRNN
import torch

model = CRNN(num_classes=80)

x = torch.randn(4, 1, 64, 300)

out = model(x)

print(out.shape)
