import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

# 1. Load CIFAR-10. It downloads automatically the first time.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
train_data = datasets.CIFAR10("data", train=True, download=True, transform=transform)
test_data = datasets.CIFAR10("data", train=False, download=True, transform=transform)

# Use a small sample so this first run is shorter.
train_loader = DataLoader(Subset(train_data, range(2000)), batch_size=32, shuffle=True)
test_loader = DataLoader(Subset(test_data, range(1000)), batch_size=32)
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
if device == "mps":
    print("Using Apple GPU (MPS)")
elif device == "cuda":
    print("Using NVIDIA GPU:", torch.cuda.get_device_name(0))
else:
    print("Using CPU (no supported GPU found)")

# 2. Load each model with pretrained weights and change its final layer to 10 classes.
resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
resnet.fc = nn.Linear(resnet.fc.in_features, 10)

efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
efficientnet.classifier[1] = nn.Linear(efficientnet.classifier[1].in_features, 10)

# Keep pretrained image features fixed; learn only each model's new final layer.
for model in (resnet, efficientnet):
    for parameter in model.parameters():
        parameter.requires_grad = False
resnet.fc.weight.requires_grad = True
resnet.fc.bias.requires_grad = True
efficientnet.classifier[1].weight.requires_grad = True
efficientnet.classifier[1].bias.requires_grad = True

# 3. Train each model's final layer, then check accuracy on the test images.
for name, model in [("ResNet-18", resnet), ("EfficientNet-B0", efficientnet)]:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()

    for epoch in range(3):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(images), labels)
            loss.backward()
            optimizer.step()
        print(name, "finished epoch", epoch + 1)

    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu()
            correct += (predictions == labels).sum().item()

    print(name, "accuracy:", round(100 * correct / 1000, 1), "%")
