import torch
from collections.abc import Sized
from typing import cast
from src.data.data_loader_v2 import LeafDiseasesDataset

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load the dataset
    data_dir = "./data/raw/Plant_leave_diseases_dataset"
    dataset = LeafDiseasesDataset(data_dir=data_dir, test_size=0.15, val_size=0.15)

    # Get the dataloaders
    train_loader, val_loader, test_loader = dataset.get_dataloaders(batch_size=32, num_workers=4)
    # Print the number of classes and the size of each dataset split
    print(f"Number of classes: {len(dataset.classes)}")
    print(f"Training set size: {len(cast(Sized, train_loader.dataset))}")
    print(f"Validation set size: {len(cast(Sized, val_loader.dataset))}")
    print(f"Test set size: {len(cast(Sized, test_loader.dataset))}")
    # Print the class names
    print(f"Class names: {dataset.classes}")
    # Print the first batch of images and labels from the training set
    for images, labels in train_loader:
        print(f"Images batch shape: {images.size()}")
        print(f"Labels batch shape: {labels.size()}")
        break  # Only print the first batch


if __name__ == "__main__":
    main()
