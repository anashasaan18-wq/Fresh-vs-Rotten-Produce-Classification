
from pathlib import Path

import pandas as pd
import numpy as np
import cv2
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

try:
    from .config import (
        RAW_DATA_DIR,
        PROCESSED_DIR,
        IMAGE_SIZE,
        BATCH_SIZE,
        NUM_WORKERS,
        SEED,
        seed_worker,
    )
except ImportError:
    from config import (
        RAW_DATA_DIR,
        PROCESSED_DIR,
        IMAGE_SIZE,
        BATCH_SIZE,
        NUM_WORKERS,
        SEED,
        seed_worker,
    )


class FruitDataset(Dataset):

    def __init__(self, manifest_csv, augment=False):
        self.df = pd.read_csv(manifest_csv)
        self.augment = augment

        operations = [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
        ]

        if augment:
            operations.extend([
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(12),
                transforms.ColorJitter(
                    brightness=0.12,
                    contrast=0.12,
                    saturation=0.12,
                ),
            ])

        operations.extend([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self.transform = transforms.Compose(operations)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        image_path = RAW_DATA_DIR / str(row["relative_path"])

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        # OpenCV CLAHE on LAB luminance channel.
        image_array = cv2.cvtColor(
            np.array(image),
            cv2.COLOR_RGB2LAB,
        )

        l_channel, a_channel, b_channel = cv2.split(
            image_array
        )

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )

        l_channel = clahe.apply(l_channel)

        image_array = cv2.cvtColor(
            cv2.merge((
                l_channel,
                a_channel,
                b_channel,
            )),
            cv2.COLOR_LAB2RGB,
        )

        image = Image.fromarray(image_array)

        tensor = self.transform(image)

        label = int(row["label_id"])
        image_id = str(row["Id"])

        return tensor, label, image_id


def make_loaders(batch_size=BATCH_SIZE):

    base = PROCESSED_DIR

    train_dataset = FruitDataset(
        base / "train_split.csv",
        augment=True,
    )

    val_dataset = FruitDataset(
        base / "validation_split.csv",
        augment=False,
    )

    test_dataset = FruitDataset(
        base / "heldout_test_split.csv",
        augment=False,
    )

    # Independent generators for reproducible shuffling.
    train_generator = torch.Generator()
    train_generator.manual_seed(SEED)

    val_generator = torch.Generator()
    val_generator.manual_seed(SEED)

    test_generator = torch.Generator()
    test_generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        worker_init_fn=seed_worker,
        generator=train_generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        worker_init_fn=seed_worker,
        generator=val_generator,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        worker_init_fn=seed_worker,
        generator=test_generator,
    )

    return train_loader, val_loader, test_loader
