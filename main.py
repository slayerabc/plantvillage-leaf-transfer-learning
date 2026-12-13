import os
from src.data.data_loader_v2 import LeafDiseasesDataset
from src.models.cnn import CNN
from src.engine.train import TrainEngine
from src.engine.evaluate import EvaluateEngine
import json
from pathlib import Path
from torchvision import models
import torch.nn as nn
import torch
import random, shutil

EPOCH = 30
OUT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 64
NUM_WORKERS = 4

def build_resnet18(num_classes, pretrained=False):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def run_cnn(dataset, device):
    torch.backends.cudnn.benchmark = True
    print(f"CNN:\nUsing device: {device}")

    train_loader, val_loader, _ = dataset.get_dataloaders(batch_size=BATCH_SIZE, num_workers= NUM_WORKERS)
    model = CNN(num_classes=len(dataset.classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fc = torch.nn.CrossEntropyLoss()

    trainer = TrainEngine(model, train_loader, val_loader, optimizer, loss_fc, device,
                      ckpt_dir=f"{OUT}/models/cnn_baseline")
    history = trainer.train(EPOCH)

    (OUT/"results/cnn_baseline").mkdir(parents=True, exist_ok=True)
    with open(OUT/"results/cnn_baseline/history.json", "w") as f:
        json.dump(history, f, indent=2)

def run_resnet18(dataset, device, pretrained= False):
    torch.backends.cudnn.benchmark = True
    print(f"resnet18_pretrained:\nUsing device: {device}")
    
    train_loader, val_loader,_ = dataset.get_dataloaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, shape=(224, 224))

    model = build_resnet18(len(dataset.classes), pretrained= pretrained)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)   # nhỏ hơn baseline, vì đang tinh chỉnh
    trainer = TrainEngine(model, train_loader, val_loader, optimizer, torch.nn.CrossEntropyLoss(), device,
                      ckpt_dir=f"{OUT}/models/resnet18_pretrained", patience=3)
    history = trainer.train(8)

    (OUT/"results/resnet18_pretrained").mkdir(parents=True, exist_ok=True)
    with open(OUT/"results/resnet18_pretrained/history.json", "w") as f:
        json.dump(history, f, indent=2)

def evaluate_cnn(dataset, device):
    model = CNN(num_classes=len(dataset.classes)).to(device)
    ckpt = torch.load(f"{OUT}/models/cnn_baseline/best.pth", weights_only=True, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()                                   

    _, _, test_loader= dataset.get_dataloaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    

    metrics = EvaluateEngine(dataset.classes)   

    with torch.no_grad():                          
        for X, y in test_loader:
            logits = model(X.to(device))
            metrics.update(logits, y)              

    # 4. Kết quả
    RES = f"{OUT}/results/cnn_baseline"
    result = metrics.compute()
    print(result)
    print(metrics.per_class().round(3).sort_values("f1").head(10))
    
    os.makedirs(RES, exist_ok=True)
    with open(f"{RES}/metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    metrics.per_class().to_csv(f"{RES}/per_class.csv")
    metrics.plot_confusion_matrix(f"{RES}/confusion_matrix.png")
    metrics.plot_roc(f"{RES}/roc_curves.png")

def evaluate_resnet18(dataset, device):
    model = build_resnet18(len(dataset.classes), pretrained=False).to(device)
    ckpt = torch.load(f"{OUT}/models/resnet18_pretrained/best.pth", weights_only=True, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _,_, test_loader = dataset.get_dataloaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, shape=(224, 224))
    

    # 3. Gom dự đoán
    metrics = EvaluateEngine(dataset.classes)
    with torch.no_grad():
        for X, y in test_loader:
            metrics.update(model(X.to(device)), y)

    # 4. Kết quả
    RES = f"{OUT}/results/resnet18_pretrained"
    result = metrics.compute()
    print(result)
    print(metrics.per_class().round(3).sort_values("f1").head(10))

    os.makedirs(RES, exist_ok=True)
    with open(f"{RES}/metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    metrics.per_class().to_csv(f"{RES}/per_class.csv")
    metrics.plot_confusion_matrix(f"{RES}/confusion_matrix.png")
    metrics.plot_roc(f"{RES}/roc_curves.png")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = LeafDiseasesDataset(f"{OUT}/raw/Plant_leave_diseases_dataset")
    run_cnn(dataset, device)
    run_resnet18(dataset, device)
    evaluate_cnn(dataset, device)
    evaluate_resnet18(dataset, device)


def save_testdataset():
    ds = LeafDiseasesDataset(f"{OUT}/data/raw/Plant_leave_diseases_dataset")
    _, _, test = ds._split_dataset()                 # seed 42: đúng tập test lúc đánh giá
    samples = ds._dataset.samples

    random.seed(0)
    out = Path(f"{OUT}/assests/examples"); out.mkdir(parents=True, exist_ok=True)
    chosen, seen = [], set()
    for i in random.sample(list(test.indices), len(test.indices)):
        path, label = samples[i]
        if label not in seen:                        # mỗi ảnh một loại khác nhau
            seen.add(label); chosen.append(path)
        if len(chosen) == 4:
            break
    for p in chosen:
        shutil.copy(p, out / f"{Path(p).parent.name}__{Path(p).name}")
    print(*sorted(out.iterdir()), sep="\n")

    
if __name__ == "__main__":
    save_testdataset()
