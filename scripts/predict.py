import torch
from torchvision.models import googlenet
from utils import predict_single_image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


pred, probs = predict_single_image(
    # image_path="/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect/data/test/Tumor/ptum3239.bmp",
     image_path="/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect/data/test/Normal/ptum2804.bmp",
    model_class=googlenet,
    model_path="/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect/models/googlenet.pth",
    device=DEVICE,
    aux_logits=False
)

print("GoogLeNet:", pred, probs)
