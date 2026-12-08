import sys
from pathlib import Path
from typing import cast

import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_loader_v2 import (
    MEAN,
    SHAPE,
    STD,
    LeafDiseasesDataset,
    TransformedSubset,
    build_transform,
)

NUM_CLASSES = 4
IMGS_PER_CLASS = 20  # 80 images: enough for a stratified 70/15/15 split


def _create_dummy_dataset(root: Path, num_classes=NUM_CLASSES, imgs_per_class=IMGS_PER_CLASS) -> Path:
    """Create an ImageFolder-style dataset: root/Class_i/sample_j.png"""
    colors = [(200, 50, 50), (50, 180, 70), (60, 110, 220), (230, 200, 40)]
    for c in range(num_classes):
        cls_dir = root / f"Class_{c}"
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(imgs_per_class):
            Image.new("RGB", (64, 64), color=colors[c % len(colors)]).save(cls_dir / f"sample_{i}.png")
    return root


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    return _create_dummy_dataset(tmp_path_factory.mktemp("plant_dummy"))


@pytest.fixture(scope="module")
def dataset(data_dir) -> LeafDiseasesDataset:
    return LeafDiseasesDataset(data_dir=str(data_dir), test_size=0.15, val_size=0.15)


# ---------- Dataset basics ----------

def test_missing_data_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        LeafDiseasesDataset(data_dir=str(tmp_path / "does_not_exist"))


def test_classes(dataset):
    assert dataset.classes == [f"Class_{i}" for i in range(NUM_CLASSES)]


# ---------- Split ----------

def test_split_has_no_overlap_and_covers_all(dataset):
    train, val, test = dataset._split_dataset()
    s_tr, s_va, s_te = set(train.indices), set(val.indices), set(test.indices)

    assert not (s_tr & s_va)
    assert not (s_tr & s_te)
    assert not (s_va & s_te)
    assert len(s_tr | s_va | s_te) == NUM_CLASSES * IMGS_PER_CLASS


def test_split_sizes_are_roughly_70_15_15(dataset):
    train, val, test = dataset._split_dataset()
    total = NUM_CLASSES * IMGS_PER_CLASS
    assert abs(len(test) - 0.15 * total) <= 2
    assert abs(len(val) - 0.15 * total) <= 2
    assert len(train) == total - len(val) - len(test)


def test_split_is_stratified(dataset):
    """Every class must appear in train, val and test."""
    for subset in dataset._split_dataset():
        labels = {dataset._dataset.targets[i] for i in subset.indices}
        assert labels == set(range(NUM_CLASSES))


def test_split_is_reproducible_with_same_seed(data_dir):
    a = LeafDiseasesDataset(str(data_dir), random_seed=42)._split_dataset()
    b = LeafDiseasesDataset(str(data_dir), random_seed=42)._split_dataset()
    for sa, sb in zip(a, b):
        assert list(sa.indices) == list(sb.indices)


def test_split_changes_with_different_seed(data_dir):
    a = LeafDiseasesDataset(str(data_dir), random_seed=1)._split_dataset()
    b = LeafDiseasesDataset(str(data_dir), random_seed=2)._split_dataset()
    assert list(a[2].indices) != list(b[2].indices)


# ---------- Transforms ----------

def test_transform_output_shape_and_type():
    img = Image.new("RGB", (300, 200))
    for train in (True, False):
        out = build_transform(train=train)(img)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (3, *SHAPE)
        assert out.dtype == torch.float32


def test_transform_custom_shape():
    out = build_transform(train=False, shape=(112, 112))(Image.new("RGB", (256, 256)))
    assert out.shape == (3, 112, 112)


def test_eval_transform_is_deterministic():
    img = Image.new("RGB", (100, 100), color=(10, 120, 240))
    t = build_transform(train=False)
    assert torch.equal(t(img), t(img))


def test_eval_transform_normalizes_correctly():
    white = Image.new("RGB", (64, 64), color=(255, 255, 255))
    out = build_transform(train=False)(white)
    for c in range(3):
        expected = (1.0 - MEAN[c]) / STD[c]
        assert torch.allclose(out[c], torch.full(SHAPE, expected), atol=1e-4)


# ---------- TransformedSubset ----------

def test_transformed_subset(dataset):
    train, _, _ = dataset._split_dataset()
    wrapped = TransformedSubset(train, build_transform(train=False, shape=(112, 112)))

    assert len(wrapped) == len(train)
    x, y = wrapped[0]
    assert isinstance(x, torch.Tensor)
    x = cast(torch.Tensor, x)
    assert x.shape == (3, 112, 112)
    assert isinstance(y, int)
    assert 0 <= y < NUM_CLASSES


# ---------- DataLoaders ----------

def test_get_dataloaders(dataset):
    train_loader, val_loader, test_loader = dataset.get_dataloaders(batch_size=4, num_workers=0)

    total = sum(len(l.dataset) for l in (train_loader, val_loader, test_loader))
    assert total == NUM_CLASSES * IMGS_PER_CLASS

    for loader in (train_loader, val_loader, test_loader):
        x, y = next(iter(loader))
        assert x.shape == (4, 3, *SHAPE)
        assert y.shape == (4,)
        assert y.dtype == torch.int64
        assert ((y >= 0) & (y < NUM_CLASSES)).all()


def test_only_train_loader_shuffles(dataset):
    train_loader, val_loader, test_loader = dataset.get_dataloaders(batch_size=4, num_workers=0)
    assert isinstance(train_loader.sampler, torch.utils.data.RandomSampler)
    assert isinstance(val_loader.sampler, torch.utils.data.SequentialSampler)
    assert isinstance(test_loader.sampler, torch.utils.data.SequentialSampler)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])