import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from utils import save_training_history_csv
import numpy as np

def train_model(train_dir, model_path, num_epochs=10, batch_size=16):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    dataset = datasets.ImageFolder(train_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Compute number of samples per class
    class_counts = np.bincount([label for _, label in dataset.samples])
    class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
    class_weights = class_weights / class_weights.sum()
    class_weights = class_weights.to(device)
    print(f"Class weights: {class_weights}")

    # Model
    model = models.squeezenet1_0(pretrained=False)
    model.classifier[1] = nn.Conv2d(512, 2, kernel_size=1)
    model.num_classes = 2
    model = model.to(device)

    # Loss cu weights
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    train_losses = []
    train_accuracies = []

    for epoch in range(num_epochs):
        model.train()
        correct, total, loss_sum = 0, 0, 0

        for x, y in loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)

        epoch_loss = loss_sum / len(loader)
        epoch_acc = correct / total
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_acc)

        print(f"[SqueezeNet] Epoch {epoch+1}, Loss={epoch_loss:.4f}, Acc={epoch_acc:.4f}")

    torch.save(model.state_dict(), model_path)

    # salveaz istoricul pe epoci
    save_training_history_csv(
        loss_list=train_losses,
        acc_list=train_accuracies,
        filename="results/history/train_history_squeezenet.csv"
    )

if __name__ == "__main__":
    train_model(
        train_dir="/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect/data/train",
        model_path="/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect/models/squeezenet.pth",
        num_epochs=10
    )
