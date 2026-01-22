import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import cv2
import numpy as np

# -----------------------
# Functie pentru salvarea metricilor si CM
# -----------------------
def save_metrics(y_true, y_pred, model_name, results_dir="results", folder=""):
    """
    Calculeaza metrici, salveaza matricea de confuzie si CSV cu predicții.
    """
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')

    print(f"\n{model_name} - Accuracy: {acc:.4f} F1: {f1:.4f} Precision: {precision:.4f} Recall: {recall:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    cm_dir = os.path.join(results_dir, "confusion_matrices")
    os.makedirs(cm_dir, exist_ok=True)
    plt.savefig(os.path.join(cm_dir, f"{folder}{model_name}_cm.png"))
    plt.close()

    # CSV cu predicții
    df = pd.DataFrame({"true": y_true, "pred": y_pred})
    pred_dir = os.path.join(results_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    df.to_csv(os.path.join(pred_dir, f"{folder}{model_name}_preds.csv"), index=False)


    return acc, f1, precision, recall, cm


def save_training_history_csv(loss_list, acc_list, filename="results/train_history.csv"):
    """
    Salvează loss și accuracy pe epoci într-un CSV pentru a le putea plota.

    Parametri:
    - loss_list: list[float] -> loss pe fiecare epocă
    - acc_list: list[float] -> accuracy pe fiecare epocă
    - filename: str -> calea și numele fișierului CSV
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    df = pd.DataFrame({
        "epoch": range(1, len(loss_list)+1),
        "loss": loss_list,
        "accuracy": acc_list
    })

    df.to_csv(filename, index=False)
    print(f"Training history saved to {filename}")




def plot_training_history(csv_file, name_pdf=None):
    """
    Plot loss și accuracy dintr-un CSV cu coloanele: epoch, loss, accuracy.

    Parametri:
    - csv_file: str -> calea CSV
    - save_pdf: str -> calea unde salvăm PDF (dacă None, nu salvăm)
    """
    df = pd.read_csv(csv_file)

    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["loss"], label="Loss", marker='o')
    plt.plot(df["epoch"], df["accuracy"], label="Accuracy", marker='x')
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title(f"Training History: {os.path.basename(csv_file)}")
    plt.legend()
    plt.grid(True)

    if name_pdf:
        os.makedirs(os.path.dirname(name_pdf), exist_ok=True)
        plt.savefig(name_pdf, format='pdf')
        print(f"✅Plot saved as PDF: {name_pdf}")

    plt.show()




