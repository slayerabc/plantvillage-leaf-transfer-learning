import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
import os

SHAPE = (224, 224)  
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
ROTATION = 15

def build_transform(train: bool, shape= SHAPE, mean= MEAN, std= STD, p= 0.5, rotation= ROTATION):
    if train:
        return transforms.Compose([
            transforms.Resize(shape),
            transforms.RandomHorizontalFlip(p=p),
            transforms.RandomRotation(rotation),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize(shape),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

class TransformedSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        image, label = self.subset[idx]
        image = self.transform(image)
        return image, label

class LeafDiseasesDataset():
    def __init__(self, data_dir, test_size=0.15, val_size=0.15, random_seed=42):
        self.data_dir = data_dir
        self.test_size = test_size
        self.val_size = val_size
        self.random_seed = random_seed
        self._dataset = datasets.ImageFolder(root=self.data_dir)

    @property
    def classes(self):
        return self._dataset.classes

    def _split_dataset(self):
        train_val_indices, test_indices = train_test_split(
            range(len(self._dataset)),
            test_size=self.test_size,
            random_state=self.random_seed,
            stratify=[label for _, label in self._dataset.samples]
        )

        val_size_adjusted = self.val_size / (1 - self.test_size)
        train_indices, val_indices = train_test_split(
            train_val_indices,
            test_size=val_size_adjusted,
            random_state=self.random_seed,
            stratify=[self._dataset.samples[i][1] for i in train_val_indices]
        )

        train_subset = torch.utils.data.Subset(self._dataset, train_indices)
        val_subset = torch.utils.data.Subset(self._dataset, val_indices)
        test_subset = torch.utils.data.Subset(self._dataset, test_indices)

        return train_subset, val_subset, test_subset

    def get_dataloaders(self, batch_size=32, num_workers=0, pin_memory=None):
        if pin_memory is None:
            pin_memory = torch.cuda.is_available()
            num_workers = min(num_workers, os.cpu_count() or 1)

        train_subset, val_subset, test_subset = self._split_dataset()

        train_transform = build_transform(train=True)
        eval_transform = build_transform(train=False)

        train_dataset = TransformedSubset(train_subset, train_transform)
        val_dataset = TransformedSubset(val_subset, eval_transform)
        test_dataset = TransformedSubset(test_subset, eval_transform)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )
        
        return train_loader, val_loader, test_loader


    




