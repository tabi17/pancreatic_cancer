import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from utils import save_training_history_csv

def train_model(train_dir, model_path, num_epochs=10, batch_size=16):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    dataset = datasets.ImageFolder(train_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = models.mobilenet_v2(pretrained=True)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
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
            train_losses.append(loss_sum)
            train_accuracies.append(correct / total)

        print(f"[MobileNet] Epoch {epoch+1} "
              f"Loss={loss_sum/len(loader):.4f} "
              f"Acc={correct/total:.4f}")

    torch.save(model.state_dict(), model_path)

    # Salvează istoricul pe epoci
    save_training_history_csv(
        loss_list=train_losses,
        acc_list=train_accuracies,
        filename="results/train_history_mobilenet.csv"
    )

if __name__ == "__main__":
    train_model(
        train_dir="/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/data/train",
        model_path="/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/models/mobilenet.pth",
        num_epochs=10
    )
