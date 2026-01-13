import torch

# создаём тензор и отправляем на GPU
x = torch.rand(3, 3).cuda()
print(x)

# проверим, где он лежит
print("Device:", x.device)