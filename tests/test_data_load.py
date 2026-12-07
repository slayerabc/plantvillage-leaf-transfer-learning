import sys
from pathlib import Path

from PIL import Image
import pytest
import torch

# Đảm bảo thư mục gốc của dự án nằm trong sys.path để import module mượt mà
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Đổi "src.dataset" thành tên module thật của bạn (ví dụ: dataset, data_loader...)
from src.data.data_loader import (
    LeaveDiseasesDataset,
    MEAN,
    SHAPE,
    STD,
    TransformTest,
    TransformTrain,
)


def _create_dummy_plantvillage(root_dir: Path, num_classes: int = 3, imgs_per_class: int = 10) -> Path:
    dataset_dir = root_dir / "data/raw/Plant_leave_diseases_dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    colors = [(200, 50, 50), (50, 180, 70), (60, 110, 220)]
    for cls_idx in range(num_classes):
        cls_dir = dataset_dir / f"Class_{cls_idx}"
        cls_dir.mkdir(parents=True, exist_ok=True)
        color = colors[cls_idx % len(colors)]

        for img_idx in range(imgs_per_class):
            img = Image.new("RGB", (256, 256), color=color)
            img.save(cls_dir / f"sample_{img_idx}.jpg")

    return dataset_dir


def test_missing_data_dir_raises():
    ds = LeaveDiseasesDataset(data_dir=None)
    with pytest.raises(ValueError, match="Data directory must be specified"):
        _ = len(ds)


def test_split_without_load_raises():
    ds = LeaveDiseasesDataset(data_dir="/nonexistent/path")
    with pytest.raises(ValueError, match="Dataset not loaded yet"):
        ds._split_dataset()


def test_dataset_len_getitem_and_classes(tmp_path: Path):
    data_dir = _create_dummy_plantvillage(tmp_path, num_classes=3, imgs_per_class=4)
    ds = LeaveDiseasesDataset(data_dir=str(data_dir))

    assert len(ds) == 12
    assert ds.classes == ["Class_0", "Class_1", "Class_2"]

    img, label = ds[0]
    assert isinstance(img, Image.Image)
    assert isinstance(label, int)
    assert 0 <= label < 3


def test_split_is_reproducible_with_fixed_seed(tmp_path: Path):
    data_dir = _create_dummy_plantvillage(tmp_path, num_classes=3, imgs_per_class=10)

    ds_1 = LeaveDiseasesDataset(data_dir=str(data_dir), test_size=0.15, val_size=0.15)
    ds_1._load_dataset()
    train_1, val_1, test_1 = ds_1._split_dataset()

    ds_2 = LeaveDiseasesDataset(data_dir=str(data_dir), test_size=0.15, val_size=0.15)
    ds_2._load_dataset()
    train_2, val_2, test_2 = ds_2._split_dataset()

    assert train_1.indices == train_2.indices
    assert val_1.indices == val_2.indices
    assert test_1.indices == test_2.indices


def test_get_dataloaders_outputs(tmp_path: Path):
    # 30 ảnh -> test=4 (15%), val=4 (15%), train=22
    data_dir = _create_dummy_plantvillage(tmp_path, num_classes=3, imgs_per_class=10)
    ds = LeaveDiseasesDataset(data_dir=str(data_dir), test_size=0.15, val_size=0.15)

    train_loader, val_loader, test_loader = ds.get_dataloaders(batch_size=4, shuffle=True)

    assert len(train_loader) == 6  # 22 ảnh / batch_size=4 -> 6 batches (last batch có 2 ảnh)
    assert len(val_loader) == 1 
    assert len(test_loader) == 1

    train_x, train_y = next(iter(train_loader))
    assert isinstance(train_x, torch.Tensor)
    assert train_x.shape == (4, 3, *SHAPE)
    assert train_y.dtype == torch.int64
    assert ((train_y >= 0) & (train_y < 3)).all()

    val_x, val_y = next(iter(val_loader))
    assert val_x.shape == (4, 3, *SHAPE)
    assert val_y.shape == (4,)

    test_x, test_y = next(iter(test_loader))
    assert test_x.shape == (4, 3, *SHAPE)
    assert test_y.shape == (4,)


def test_transform_classes(tmp_path: Path):
    data_dir = _create_dummy_plantvillage(tmp_path, num_classes=2, imgs_per_class=5)
    ds = LeaveDiseasesDataset(data_dir=str(data_dir), test_size=0.2, val_size=0.2)
    ds._load_dataset()
    train_sub, _, test_sub = ds._split_dataset()

    train_wrapped = TransformTrain(train_sub, shape=(112, 112), mean=MEAN, std=STD)
    test_wrapped = TransformTest(test_sub, shape=(112, 112), mean=MEAN, std=STD)

    x_tr, y_tr = train_wrapped[0]
    x_te, y_te = test_wrapped[0]

    assert x_tr.shape == (3, 112, 112)
    assert x_te.shape == (3, 112, 112)
    assert isinstance(y_tr, int)
    assert isinstance(y_te, int)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])