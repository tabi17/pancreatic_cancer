from Proiect_v.scripts.utils import plot_training_history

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