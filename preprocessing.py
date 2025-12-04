import pandas as pd
import numpy as np
import os
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Optional, Tuple

# data loaders
class ImageDataset(Dataset):
    """
    Dataset that loads image arrays from .dat memmaps and labels from Feather files.
    Can be used for binary classification or regression depending on bool_regression.
    """

    def __init__(
        self,
        image_files,
        label_files,
        transform=None,
        label_name="Ret_20d",
        bool_regression=False,
    ):
        if len(image_files) != len(label_files):
            raise ValueError("image_files and label_files must have the same length")

        self.transform = transform
        self.label_name = label_name
        self.bool_regression = bool_regression

        imgs_list = []
        labels_list = []

        for img_path, lbl_path in zip(image_files, label_files):
            # load images as memmap and reshape to (N, 1, 64, 60)
            img = np.memmap(img_path, dtype=np.uint8, mode="r")
            img = img.reshape((-1, 1, 64, 60))

            # load labels and select the requested column
            lbl = pd.read_feather(lbl_path)[self.label_name].values

            # drop entries where label is NaN (align with original code)
            valid = ~np.isnan(lbl)
            if valid.any():
                imgs_list.append(img[valid])
                labels_list.append(lbl[valid])

        if not imgs_list:
            raise ValueError("No valid samples found (all labels are NaN)")

        self.images = np.concatenate(imgs_list, axis=0)
        self.labels = np.concatenate(labels_list, axis=0)

        # For classification, convert negative returns to 0 and non-negative to 1
        if not self.bool_regression:
            self.labels = np.where(self.labels < 0, 0, 1).astype(np.int64)

        # convert to torch tensors
        self.images = torch.tensor(self.images, dtype=torch.float32)
        self.labels = (
            torch.tensor(self.labels, dtype=torch.float32)
            if self.bool_regression
            else torch.tensor(self.labels, dtype=torch.long)
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.images[idx]
        y = self.labels[idx]
        if self.transform:
            x = self.transform(x)
        return x, y


def load_data(
    batch_size=128,
    num_workers=4,
    transform=None,
    labelName="Ret_20d",
    bool_regression=False,
    data_dir="./img_data/monthly_20d",
    ):
    """
    Splits data by file groups: first 8 files -> train/validation (70/30 split),
    remaining files -> test. Returns train, valid, test DataLoaders.
    """
    data_path = Path(data_dir)
    image_files = sorted([str(p) for p in data_path.glob("*_images.dat")])
    label_files = sorted([str(p) for p in data_path.glob("*_labels_w_delay.feather")])

    if not image_files or not label_files:
        raise FileNotFoundError(f"No image or label files found in {data_dir}")

    split_index = 8
    # training/validation use first `split_index` files
    dataset = ImageDataset(
        image_files[:split_index],
        label_files[:split_index],
        transform=transform,
        label_name=labelName,
        bool_regression=bool_regression,
    )

    train_size = int(0.7 * len(dataset))
    valid_size = len(dataset) - train_size
    train_dataset, valid_dataset = torch.utils.data.random_split(dataset, [train_size, valid_size])

    # test uses remaining files
    test_dataset = ImageDataset(
        image_files[split_index:],
        label_files[split_index:],
        transform=transform,
        label_name=labelName,
        bool_regression=bool_regression,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"Train size: {len(train_loader.dataset)}")
    print(f"Validation size: {len(valid_loader.dataset)}")
    print(f"Test size: {len(test_loader.dataset)}")

    return train_loader, valid_loader, test_loader