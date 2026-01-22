import os
import json
import logging
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from train_googlenet import train_model as train_googlenet
from train_mobilenet import train_model as train_mobilenet
from train_squeezenet import train_model as train_squeezenet
from test_model import test_model
from ensemble_voting import ensemble_voting
from dataset import get_test_loader

TRAIN_DIR = "/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/data/train"
TEST_DIR = "/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/data/test"

MODELS_DIR = "/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/models"
RESULTS_DIR = "/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/results"

LOG_DIR = f"{RESULTS_DIR}/logs"
METRICS_DIR = f"{RESULTS_DIR}/metrics"
PLOTS_DIR = f"{RESULTS_DIR}/plots"
PRED_DIR = f"{RESULTS_DIR}/predictions"

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)
from utils import plot_training_history

# LOGGING

logging.basicConfig(
    filename=f"{LOG_DIR}/run.log",
    level=logging.INFO,
    format="%(asctime)s - %(message)s"
)

logging.info("=== START PIPELINE ===")


# 1️⃣ TRAIN

logging.info("Training GoogleNet")
train_googlenet(TRAIN_DIR, f"{MODELS_DIR}/googlenet.pth")

logging.info("Training MobileNet")
train_mobilenet(TRAIN_DIR, f"{MODELS_DIR}/mobilenet.pth")

logging.info("Training SqueezeNet")
train_squeezenet(TRAIN_DIR, f"{MODELS_DIR}/squeezenet.pth")


# 2️⃣ TEST + SAVE METRICS

def evaluate_and_save(name, model_path):
    metrics = test_model(model_path, TEST_DIR, name)

    # save metrics as JSON
    with open(f"{METRICS_DIR}/{name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # save confusion matrix as TXT
    cm = np.array(metrics["confusion_matrix"])
    np.savetxt(f"{METRICS_DIR}/{name}_confusion_matrix.txt", cm, fmt="%d")

    # plot confusion matrix
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Tumor"]
    )
    disp.plot(cmap="Blues")
    plt.title(f"{name.upper()} Confusion Matrix")
    plt.savefig(f"{PLOTS_DIR}/{name}_confusion_matrix.png")
    plt.close()

    logging.info(f"{name} accuracy = {metrics['accuracy']:.4f}")
    return metrics["accuracy"]


acc_g = evaluate_and_save("googlenet", f"{MODELS_DIR}/googlenet.pth")
acc_m = evaluate_and_save("mobilenet", f"{MODELS_DIR}/mobilenet.pth")
acc_s = evaluate_and_save("squeezenet", f"{MODELS_DIR}/squeezenet.pth")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 2 #normal si tumor

ensemble_acc = ensemble_voting(
    models_info=[
        ("googlenet", "/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/models/googlenet.pth"),
        ("squeezenet", "/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/models/squeezenet.pth"),
        ("mobilenet", "/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/models/mobilenet.pth"),
    ],
    test_loader = get_test_loader(),
    num_classes=NUM_CLASSES,
    device =DEVICE
)



with open(f"{METRICS_DIR}/ensemble_metrics.json", "w") as f:
    json.dump({"accuracy": ensemble_acc}, f, indent=4)

hard_acc, soft_acc = ensemble_acc
logging.info(f"Ensemble accuracy -> Hard: {hard_acc:.4f}, Soft: {soft_acc:.4f}")



summary = {
    "GoogleNet": acc_g,
    "MobileNet": acc_m,
    "SqueezeNet": acc_s,
    "Ensemble": ensemble_acc
}

with open(f"{RESULTS_DIR}/summary.json", "w") as f:
    json.dump(summary, f, indent=4)

logging.info("=== END PIPELINE ===")

print("\nFINAL RESULTS")
for k, v in summary.items():
    if isinstance(v, tuple):
        print(f"{k}: ", end="")
        print(", ".join(f"{x:.4f}" for x in v))  # afișează fiecare float din tuple
    else:
        print(f"{k}: {v:.4f}")




plot_training_history(
    csv_file="results/train_history_googlenet.csv",
    name_pdf="results/train_history_googlenet.pdf"
)


plot_training_history(
    csv_file="results/train_history_squeezenet.csv",
    name_pdf="results/train_history_squeezenet.pdf"
)


plot_training_history(
    csv_file="results/train_history_mobilenet.csv",
    name_pdf="results/train_history_mobilenet.pdf"
)