import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

try:
    from .config import (
        RAW_DATA_DIR,
        PROCESSED_DIR,
        RESULTS_DIR,
        MODELS_DIR,
        CLASS_NAMES,
        SEED,
        NUM_WORKERS,
        seed_worker,
    )
except ImportError:
    from config import (
        RAW_DATA_DIR,
        PROCESSED_DIR,
        RESULTS_DIR,
        MODELS_DIR,
        CLASS_NAMES,
        SEED,
        NUM_WORKERS,
        seed_worker,
    )


NUM_CLASSES = len(CLASS_NAMES)
BASELINE_IMAGE_SIZE = 64
BATCH_SIZE = 32

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def apply_clahe(image):
    """Apply CLAHE to the LAB lightness channel."""

    image = np.array(image.convert("RGB"))
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    lightness, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(lightness)

    lab = cv2.merge((enhanced, a, b))
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    return Image.fromarray(result)


class FlatImageDataset(Dataset):
    def __init__(self, csv_path, training=False):
        self.df = pd.read_csv(csv_path)
        self.training = training

        self.train_transform = transforms.Compose([
            transforms.Resize((BASELINE_IMAGE_SIZE, BASELINE_IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(12),
            transforms.ColorJitter(
                brightness=0.12,
                contrast=0.12,
                saturation=0.12
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

        self.eval_transform = transforms.Compose([
            transforms.Resize((BASELINE_IMAGE_SIZE, BASELINE_IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        image_path = RAW_DATA_DIR / str(row["relative_path"])

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = apply_clahe(image)

        if self.training:
            image = self.train_transform(image)
        else:
            image = self.eval_transform(image)

        label = int(row["label_id"])

        return image, label


class MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 64 * 64, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x):
        return self.net(x)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),

            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, NUM_CLASSES),
        )

    def forward(self, x):
        return self.net(x)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def create_loader(dataset, shuffle=False, generator=None):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        worker_init_fn=seed_worker,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )


def measure_inference(model, test_loader, device):
    """
    Measure model forward-pass time only.
    Data loading and CPU-to-device transfer are excluded.
    """

    model.eval()

    first_x, _ = next(iter(test_loader))
    warmup_x = first_x[:min(4, len(first_x))].to(device)

    with torch.no_grad():
        for _ in range(5):
            model(warmup_x)

    synchronize(device)

    total_images = 0
    total_seconds = 0.0

    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(device)

            synchronize(device)
            start = time.perf_counter()

            model(images)

            synchronize(device)
            total_seconds += time.perf_counter() - start

            total_images += len(images)

    inference_ms = (
        total_seconds * 1000 / max(total_images, 1)
    )

    return inference_ms


def fit_eval(model, name, epochs=8):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_dataset = FlatImageDataset(
        PROCESSED_DIR / "train_split.csv",
        training=True
    )

    val_dataset = FlatImageDataset(
        PROCESSED_DIR / "validation_split.csv",
        training=False
    )

    test_dataset = FlatImageDataset(
        PROCESSED_DIR / "heldout_test_split.csv",
        training=False
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = create_loader(
        train_dataset,
        shuffle=True,
        generator=generator
    )

    val_loader = create_loader(val_dataset)
    test_loader = create_loader(test_dataset)

    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3
    )

    loss_fn = nn.CrossEntropyLoss()

    best_accuracy = -1.0
    best_state = None
    history = []

    training_start = time.perf_counter()

    for epoch in range(epochs):
        model.train()

        total_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)

        model.eval()

        val_labels = []
        val_predictions = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)

                outputs = model(images)
                predictions = outputs.argmax(dim=1)

                val_predictions.extend(
                    predictions.cpu().tolist()
                )

                val_labels.extend(labels.tolist())

        val_accuracy = accuracy_score(
            val_labels,
            val_predictions
        )

        average_loss = total_loss / len(train_dataset)

        history.append({
            "epoch": epoch + 1,
            "train_loss": average_loss,
            "val_accuracy": val_accuracy,
        })

        print(
            f"{name} | Epoch {epoch + 1}/{epochs} "
            f"| Loss: {average_loss:.4f} "
            f"| Validation Accuracy: {val_accuracy:.4f}"
        )

        if val_accuracy > best_accuracy or best_state is None:
            best_accuracy = val_accuracy

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    synchronize(device)
    training_seconds = time.perf_counter() - training_start

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final evaluation on the held-out test set.
    # Do not use this set for model selection.
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            y_pred.extend(predictions.cpu().tolist())
            y_true.extend(labels.tolist())

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

    inference_ms = measure_inference(
        model,
        test_loader,
        device
    )

    metrics = {
        "model": name,
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "training_seconds": training_seconds,
        "inference_ms_per_image": inference_ms,
        "parameter_count": sum(
            parameter.numel()
            for parameter in model.parameters()
        ),
        "best_validation_accuracy": best_accuracy,
    }

    # Save model checkpoint.
    output_dir = MODELS_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "best_model.pth"
    torch.save(model.state_dict(), checkpoint_path)

    metrics["model_size_mb"] = (
        checkpoint_path.stat().st_size / (1024 ** 2)
    )

    # Save results.
    metrics_dir = RESULTS_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(history).to_csv(
        metrics_dir / f"{name}_history.csv",
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        metrics_dir / f"{name}_metrics.csv",
        index=False
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        metrics_dir / f"{name}_classification_report.csv"
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES))
    )

    pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        metrics_dir / f"{name}_confusion_matrix.csv"
    )

    print(f"\n{name} evaluation completed.")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {f1:.4f}")
    print(f"Inference: {inference_ms:.4f} ms/image")
    print(f"Model size: {metrics['model_size_mb']:.2f} MB")

    return model, metrics


if __name__ == "__main__":
    fit_eval(MLP(), "MLP", epochs=8)
    fit_eval(SmallCNN(), "CustomCNN", epochs=8)
