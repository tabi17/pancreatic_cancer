# dataset.py
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_train_loader(train_dir="/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/data/train", batch_size=16):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    dataset = datasets.ImageFolder(train_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader

def get_test_loader(test_dir="/home/tabita17/Documents/SCHOOL/M1/IAADPI/proiect/Proiect_v/data/test", batch_size=1):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    dataset = datasets.ImageFolder(test_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return loader



