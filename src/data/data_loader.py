import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset

SHAPE = (224, 224)  
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
ROTATION = 15

class Transform(Dataset):
    def __init__(self, shape=SHAPE, mean=MEAN, std=STD, p = 0.5, rotation = ROTATION):
        self.shape = shape
        self.mean = mean
        self.std = std
        self.p = p
        self.rotation = rotation
        

    def __getitem__(self, idx):
        raise NotImplementedError("Transform __getitem__ method must be implemented in subclasses.")

class TransformTrain(Transform):
    def __init__(self, subset, shape=SHAPE, mean=MEAN, std=STD, p=0.5, rotation=ROTATION):
        super().__init__(shape=shape, mean=mean, std=std, p=p, rotation=rotation)
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    @property
    def transform(self):
        return transforms.Compose([
            transforms.Resize(self.shape),
            transforms.RandomHorizontalFlip(p=self.p),
            transforms.RandomRotation(self.rotation),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std),
        ])

    def __getitem__(self, idx):
        image, label = self.subset[idx]
        image = self.transform(image)
        return image, label

    

class TransformTest(Transform):
    def __init__(self, subset, shape=SHAPE, mean=MEAN, std=STD):
        super().__init__(shape=shape, mean=mean, std=std)
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    @property
    def transform(self):
        return transforms.Compose([
            transforms.Resize(self.shape),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std),
        ])

    def __getitem__(self, idx):
        image, label = self.subset[idx]
        image = self.transform(image)
        return image, label

class LeaveDiseasesDataset(Dataset):
    def __init__(self,
                 data_dir = None,
                 test_size = 0.15,
                 val_size = 0.15) -> None:
        self.data_dir = data_dir
        self.test_size = test_size
        self.val_size = val_size
        self._dataset = None


    def _load_dataset(self):
        if self.data_dir is None:
            raise ValueError("Data directory must be specified.")

        self._dataset = datasets.ImageFolder(root=self.data_dir)

    def _split_dataset(self):
        if self._dataset is None:
            raise ValueError("Dataset not loaded yet. Call _load_dataset() first.")

        total_size = len(self._dataset)
        test_size = int(total_size * self.test_size)
        val_size = int(total_size * self.val_size)
        train_size = total_size - test_size - val_size

        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            self._dataset, [train_size, val_size, test_size],
            generator= torch.Generator().manual_seed(42)
        )

        return train_dataset, val_dataset, test_dataset

    @property
    def classes(self):
        if self._dataset is None:
            self._load_dataset()
        dataset = self._dataset
        if dataset is None:
            raise RuntimeError("Dataset failed to load.")
        return dataset.classes

    def get_dataloaders(self, batch_size=32, shuffle=True):
        self._load_dataset()
        train_sub, val_sub, test_sub = self._split_dataset()

        train_dataset = TransformTrain(train_sub)
        val_dataset = TransformTest(val_sub)
        test_dataset = TransformTest(test_sub)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader, test_loader

    def __len__(self):
        if self._dataset is None:
            self._load_dataset()
        dataset = self._dataset
        if dataset is None:
            raise RuntimeError("Dataset failed to load.")
        return len(dataset)

    def __getitem__(self, idx):
        if self._dataset is None:
            self._load_dataset()
        dataset = self._dataset
        if dataset is None:
            raise RuntimeError("Dataset failed to load.")
        return dataset[idx]
        

    




