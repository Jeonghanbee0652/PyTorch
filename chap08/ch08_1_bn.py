# 8.3.1 배치 정규화 (FashionMNIST, 일반 모델 vs 배치 정규화 모델)
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

DATA = '../../080289/chap08/data/'          # 책 예제 폴더의 데이터 사용

trainset = torchvision.datasets.FashionMNIST(root=DATA, train=True, download=True,
                                             transform=transforms.ToTensor())

# 데이터 확인 (batch_size=4)
batch_size = 4
trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
dataiter = iter(trainloader)
images, labels = next(dataiter)              # 책: dataiter.next() -> next(dataiter)
print(images.shape)
print(images[0].shape)
print(labels[0].item())

img = torchvision.utils.make_grid(images)
plt.figure(figsize=(batch_size * 4, 4))
plt.axis('off')
plt.imshow(np.transpose(img.numpy(), (1, 2, 0)))
plt.title([str(x.item()) for x in labels])
plt.show()                                   # 이미지 창을 닫으면 다음으로 진행

class NormalNet(nn.Module):
    def __init__(self):
        super(NormalNet, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(784, 48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, 10)
        )
    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.classifier(x)

class BNNet(nn.Module):
    def __init__(self):
        super(BNNet, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(784, 48),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Linear(24, 10)
        )
    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.classifier(x)

model = NormalNet()
print(model)
model_bn = BNNet()
print(model_bn)

batch_size = 512
trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)

loss_fn = nn.CrossEntropyLoss()
opt = optim.SGD(model.parameters(), lr=0.01)
opt_bn = optim.SGD(model_bn.parameters(), lr=0.01)

loss_arr = []
loss_bn_arr = []
max_epochs = 20

for epoch in range(max_epochs):
    for i, data in enumerate(trainloader, 0):
        inputs, labels = data
        opt.zero_grad()
        outputs = model(inputs)
        loss = loss_fn(outputs, labels)
        loss.backward()
        opt.step()

        opt_bn.zero_grad()
        outputs_bn = model_bn(inputs)
        loss_bn = loss_fn(outputs_bn, labels)
        loss_bn.backward()
        opt_bn.step()

        loss_arr.append(loss.item())
        loss_bn_arr.append(loss_bn.item())
    print(f'epoch {epoch+1:2d}/{max_epochs}  Normal loss: {loss.item():.4f}  BatchNorm loss: {loss_bn.item():.4f}')

# 책은 에포크마다 그래프를 그림 -> .py에서는 창이 20번 뜨므로 마지막에 한 번만 그림
plt.plot(loss_arr, 'yellow', label='Normal')
plt.plot(loss_bn_arr, 'blue', label='BatchNorm')
plt.legend()
plt.show()