import torch
import torch.nn as nn
from torchvision import models
import torch.nn.functional as F


def build_model(model_name, num_classes):
    if model_name == "googlenet":
        model = models.googlenet(
            weights=None,
            aux_logits=False,
            num_classes=num_classes
        )

    elif model_name == "squeezenet":
        model = models.squeezenet1_0(weights=None)
        model.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=1)

    elif model_name == "mobilenet":
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes
        )

    else:
        raise ValueError("Model necunoscut")

    return model


def ensemble_voting(models_info, test_loader, device, num_classes):
    models_list = []

    # =============================
    # Load models
    # =============================
    for name, path in models_info:
        model = build_model(name, num_classes)
        model.load_state_dict(torch.load(path, map_location=device))
        model.to(device)
        model.eval()
        models_list.append(model)

    correct_hard = 0
    correct_soft = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            logits_list = []
            probs_list = []

            for model in models_list:
                outputs = model(images)

                if isinstance(outputs, tuple):  # GoogLeNet safety
                    outputs = outputs[0]

                logits_list.append(outputs)
                probs_list.append(F.softmax(outputs, dim=1))

            # =============================
            # HARD VOTING
            # =============================
            preds = [torch.argmax(l, dim=1) for l in logits_list]
            preds = torch.stack(preds)              # [n_models, batch]
            hard_preds, _ = torch.mode(preds, dim=0)

            # =============================
            # SOFT VOTING
            # =============================
            avg_probs = torch.mean(torch.stack(probs_list), dim=0)
            soft_preds = torch.argmax(avg_probs, dim=1)

            total += labels.size(0)
            correct_hard += (hard_preds == labels).sum().item()
            correct_soft += (soft_preds == labels).sum().item()

    acc_hard = 100 * correct_hard / total
    acc_soft = 100 * correct_soft / total

    print("\n===== ENSEMBLE RESULTS =====")
    print(f"Hard Voting Accuracy : {acc_hard:.2f}%")
    print(f"Soft Voting Accuracy : {acc_soft:.2f}%")

    return acc_hard, acc_soft


# =============================
# RULARE DIRECTĂ
# =============================
if __name__ == "__main__":
    from dataset import get_test_loader

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_CLASSES = 2

    test_loader = get_test_loader()

    models_info = [
        ("googlenet", "/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/models/googlenet.pth"),
        ("squeezenet", "/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/models/squeezenet.pth"),
        ("mobilenet", "/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/models/mobilenet.pth"),
    ]

    ensemble_voting(
        models_info=models_info,
        test_loader=test_loader,
        device=DEVICE,
        num_classes=NUM_CLASSES
    )
