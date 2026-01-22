import os
import torch
import torch.nn as nn
import numpy as np
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix

def load_model(model_name, model_path, device):

    if model_name == "googlenet":
        model = models.googlenet(pretrained=False, aux_logits=False)
        model.fc = nn.Linear(model.fc.in_features, 2)

    elif model_name == "mobilenet":
        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = nn.Linear(model.last_channel, 2)

    elif model_name == "squeezenet":
        model = models.squeezenet1_0(pretrained=False)
        model.classifier[1] = nn.Conv2d(512, 2, kernel_size=1)
        model.num_classes = 2

    else:
        raise ValueError("Unknown model name")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def test_model(model_path, test_dir, model_name, save_predictions=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    dataset = datasets.ImageFolder(test_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    model = load_model(model_name, model_path, device)

    y_true, y_pred = [], []
    predictions = []

    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            x = x.to(device)
            output = model(x)
            pred = output.argmax(1).item()

            y_true.append(y.item())
            y_pred.append(pred)

            if save_predictions:
                predictions.append({
                    "image": dataset.samples[i][0],
                    "true_label": dataset.classes[y.item()],
                    "predicted_label": dataset.classes[pred]
                })

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n[{model_name.upper()}] TEST RESULTS")
    print(f"Accuracy: {acc:.4f}")
    print("Confusion matrix:")
    print(cm)

    return {
        "accuracy": acc,
        "confusion_matrix": cm.tolist(),
        "predictions": predictions
    }



if __name__ == "__main__":
    results = test_model(
        model_path="/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/models/googlenet.pth",
        test_dir="/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/data/test",
        model_name="googlenet"
    )
