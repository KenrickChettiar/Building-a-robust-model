import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18, resnet34, resnet50, ResNet18_Weights, ResNet34_Weights
from torchvision import transforms
import torch.nn.functional as F
import time


# the dataset is provided as a .npz file (compressed numpy archive)
# it contains two arrays:
# images: uint8 array of shape (N, 3, 32, 32), values in [0, 255]
# labels: integer class labels in range [0, 8]
# we divide images by 255.0 to get float values in [0, 1]

data = np.load("/home/atml_team045/tml26_task3/train.npz")
images = torch.from_numpy(data["images"]).float() / 255.0
labels = torch.from_numpy(data["labels"]).long()


torch.manual_seed(42)

N = len(images)
perm = torch.randperm(N)

images = images[perm]
labels = labels[perm]
valsize = 5000

val_images = images[:valsize]
val_labels = labels[:valsize]
train_images = images[valsize:]
train_labels = labels[valsize:]
ind = len(train_images) // 2
images1 = train_images[:ind]
labels1 = train_labels[:ind]
images2 = train_images[ind:]
labels2 = train_labels[ind:]
dataset1 = TensorDataset(images1, labels1)
dataset2 = TensorDataset(images2, labels2)

loader1 = DataLoader(
    dataset1,
    batch_size=512,
    shuffle=True
)
loader2 = DataLoader(
    dataset2,
    batch_size=512,
    shuffle=True
)
val_dataset = TensorDataset(
    val_images,
    val_labels
)
val_loader = DataLoader(
    val_dataset,
    batch_size=512,
    shuffle=False
)
augmentimgs = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip()
])
# print("Dataset size:", len(dataset))
print("Dataset size:", N)
print("First half:", len(dataset1))
print("Second half:", len(dataset2))
print("Image shape:", images.shape)
print("Label range:", labels.min().item(), "to", labels.max().item())

NUM_CLASSES = 9

# pick one of: resnet18, resnet34, resnet50
model = resnet18(weights=ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

# resnet34 example
# model = resnet34(weights=ResNet34_Weights.DEFAULT)
# model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

# resnet50 example
# model = resnet50(weights=None)
# model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = model.to(device)

def pgd_samps(model, images, labels,
               eps=8/255,
               stepsize=2/255,
               steps=10):

    model.eval()

    adversarial = images.clone().detach()
    adversarial = adversarial + torch.empty_like(adversarial).uniform_(-eps, eps)
    adversarial = torch.clamp(adversarial, 0, 1)

    for _ in range(steps):

        adversarial.requires_grad_(True)

        outputs = model(adversarial)
        loss = F.cross_entropy(outputs, labels)

        grad = torch.autograd.grad(
            loss,
            adversarial,
            retain_graph=False,
            create_graph=False
        )[0]

        adversarial = adversarial.detach() + stepsize * grad.sign()

        delta = torch.clamp(
            adversarial - images,
            min=-eps,
            max=eps
        )

        adversarial = torch.clamp(
            images + delta,
            min=0,
            max=1
        ).detach()

    return adversarial

def fgsm_samps(model, images, labels, eps=8/255):
    model.eval()
    images = images.clone().detach().requires_grad_(True)

    outputs = model(images)
    loss = F.cross_entropy(outputs, labels)

    grad = torch.autograd.grad(
        loss,
        images,
        retain_graph=False,
        create_graph=False
    )[0]
    adv = images + eps * grad.sign()
    adv = torch.clamp(adv, 0, 1)
    return adv.detach()

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * targets.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    return (
        total_loss / total,
        100.0 * correct / total
    )

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    weight_decay=1e-4,
    nesterov=True
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=100
)
EPOCHS = 100
for epoch in range(EPOCHS):
    model.train()
    currentloss = 0.0
    correct = 0
    total_examples = 0
    for imgs, targets in loader1:
        imgs = torch.stack(
    [augmentimgs(img) for img in imgs]
)
        imgs = imgs.to(device)
        targets = targets.to(device)
        model.train()
        optimizer.zero_grad()
        outputs = model(imgs)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        currentloss += loss.item() * targets.size(0)
        total_examples += targets.size(0)

    epoch_loss = currentloss / total_examples
    train_acc = 100.0 *correct / total_examples

    val_loss, val_acc = evaluate(
    model,
    val_loader,
    criterion,
    device
    )
    scheduler.step()
    current_lr = optimizer.param_groups[0]["lr"]
    print(current_lr)
#Training with the second half + adversarial sampels
EPOCHS = 100
for epoch in range(EPOCHS):
    model.train()
    currentloss = 0.0
    total_examples = 0 
    correct = 0
    for imgs, targets in loader2:
        imgs = torch.stack(
    [augmentimgs(img) for img in imgs]
    )
        imgs = imgs.to(device)
        targets = targets.to(device)
        adv_imgs = pgd_samps(
            model,
            imgs,
            targets,
            eps=8/255,
            stepsize=2/255,
            steps=10
        )
        adv_fgsm = fgsm_samps(
    model,
    imgs,
    targets,
    eps=8/255
)

        # Combining all sampels
        train_imgs = torch.cat(
            [imgs, adv_imgs, adv_fgsm],
            dim=0
        )
        train_targets = torch.cat(
            [targets, targets, targets ],
            dim=0
        )
        model.train()
        optimizer.zero_grad()
        outputs = model(train_imgs)
        preds = outputs.argmax(dim=1)
        correct += (preds == train_targets).sum().item()
        loss = criterion(outputs, train_targets)
        loss.backward()
        optimizer.step()
        currentloss += loss.item() * train_targets.size(0)
        total_examples += train_targets.size(0)
    epoch_loss = currentloss / total_examples
    train_acc = 100.0 * correct / total_examples
    scheduler.step()
    val_loss, val_acc = evaluate(
    model,
    val_loader,
    criterion,
    device
)

# sanity check -- output shape must be (1, 9)
# model.eval()
# with torch.no_grad():
#     out = model(torch.randn(1, 3, 32, 32))
# print("Output shape:", out.shape)

# save only the state dict, not the full model instance
torch.save(model.state_dict(), "model.pt")