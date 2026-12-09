import torch
from collections.abc import Sized
from typing import cast
import os
from src.data.data_loader_v2 import LeafDiseasesDataset
from src.models.cnn import CNN, load_checkpoint
from src.engine.train import TrainEngine
from src.engine.evaluate import EvaluateEngine
import json
from pathlib import Path

EPOCH = 30

def main():
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load the dataset
    data_dir = "./data/raw/Plant_leave_diseases_dataset"
    dataset = LeafDiseasesDataset(data_dir=data_dir, test_size=0.15, val_size=0.15)

    # Get the dataloaders
    train_loader, val_loader, test_loader = dataset.get_dataloaders(batch_size=64, num_workers= 4)
    model = CNN(num_classes=len(dataset.classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fc = torch.nn.CrossEntropyLoss()

    trainer = TrainEngine(model, train_loader, val_loader, optimizer, loss_fc, device)
    history = trainer.train(EPOCH)

    Path("results/cnn_baseline").mkdir(parents=True, exist_ok=True)
    with open("results/cnn_baseline/history.json", "w") as f:
        json.dump(history, f, indent=2)

    
if __name__ == "__main__":
    main()
