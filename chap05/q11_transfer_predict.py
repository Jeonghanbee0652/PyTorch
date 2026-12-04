import warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

resnet18 = models.resnet18()
resnet18.fc = nn.Linear(512, 2)
resnet18.load_state_dict(torch.load('model/12.pth', map_location=device))   # 마지막(13번째) 에포크 모델
resnet18.to(device)
resnet18.eval()

test_path = '../../080289/chap05/data/catanddog/test'
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])
test_dataset = torchvision.datasets.ImageFolder(root=test_path, transform=transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, num_workers=0, shuffle=True)

def im_convert(tensor):
    image = tensor.clone().detach().numpy()
    image = image.transpose(1, 2, 0)
    image = image * (np.array((0.5, 0.5, 0.5)) + np.array((0.5, 0.5, 0.5)))
    image = image.clip(0, 1)
    return image

classes = {0: 'cat', 1: 'dog'}
dataiter = iter(test_loader)
images, labels = next(dataiter)              # 책: dataiter.next()
with torch.no_grad():
    output = resnet18(images.to(device))     # 책은 학습 안 된 model을 사용 -> 학습한 resnet18로
_, preds = torch.max(output, 1)
preds = preds.cpu()

fig = plt.figure(figsize=(25, 4))
for idx in np.arange(20):
    ax = fig.add_subplot(2, 10, idx+1, xticks=[], yticks=[])
    plt.imshow(im_convert(images[idx]))
    # 책의 a.set_title(classes[labels[i].item()]) 줄은 오타라 뺌
    ax.set_title("{}({})".format(str(classes[preds[idx].item()]), str(classes[labels[idx].item()])),
                 color=("green" if preds[idx] == labels[idx] else "red"))
plt.subplots_adjust(bottom=0.2, top=0.6, hspace=0)
plt.show()