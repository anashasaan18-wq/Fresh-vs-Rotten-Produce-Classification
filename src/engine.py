import time
import copy

import torch
import pandas as pd
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

try:
    from .config import (
        MODELS_DIR,
        RESULTS_DIR,
        CLASS_NAMES,
        SEED,
        set_seed,
    )
    from .models import (
        build_model,
        freeze_backbone,
        unfreeze_last_stage,
    )
except ImportError:
    from config import (
        MODELS_DIR,
        RESULTS_DIR,
        CLASS_NAMES,
        SEED,
        set_seed,
    )
    from models import (
        build_model,
        freeze_backbone,
        unfreeze_last_stage,
    )


def logits_of(output):
    """Get the main classification logits."""
    return output.logits if hasattr(output, "logits") else output


def set_batchnorm_eval(model):
    """Keep BatchNorm running statistics fixed."""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def calculate_validation(model, loader, device, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            y = y.to(device)

            output = model(x)
            logits = logits_of(output)

            loss = criterion(logits, y)

            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)

    if total == 0:
        raise ValueError("Validation loader is empty.")

    return total_loss / total, correct / total


def train_phase(
    model,
    name,
    train_loader,
    val_loader,
    device,
    epochs,
    lr,
    phase,
):
    model.to(device)

    trainable_parameters = [
        p for p in model.parameters() if p.requires_grad
    ]

    if not trainable_parameters:
        raise ValueError(f"No trainable parameters found for {name}.")

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=lr,
    )

    criterion = nn.CrossEntropyLoss()

    best_accuracy = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history = []

    for epoch in range(epochs):
        model.train()
        set_batchnorm_eval(model)

        running_loss = 0.0
        train_correct = 0
        train_total = 0

        for x, y, _ in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            output = model(x)
            logits = logits_of(output)

            loss = criterion(logits, y)

            # InceptionV3 auxiliary classifier loss.
            aux_logits = getattr(output, "aux_logits", None)

            if aux_logits is not None:
                loss = loss + 0.4 * criterion(aux_logits, y)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(1) == y
            ).sum().item()

            train_total += len(y)

        if train_total == 0:
            raise ValueError("Training loader is empty.")

        train_loss = running_loss / train_total
        train_accuracy = train_correct / train_total

        val_loss, val_accuracy = calculate_validation(
            model,
            val_loader,
            device,
            criterion,
        )

        history.append({
            "phase": phase,
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_accuracy,
            "val_accuracy": val_accuracy,
        })

        print(
            f"{name} | {phase} | "
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

        # Select the best epoch using validation accuracy.
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)

    return model, history, best_accuracy, best_state


def evaluate(model, name, loader, device):
    """Evaluate once on the held-out test set."""

    model.eval()

    ys = []
    predictions = []

    elapsed = 0.0
    total_images = 0

    warmup_batch = next(iter(loader), None)

    if warmup_batch is None:
        raise ValueError("Test loader is empty.")

    warmup_x = warmup_batch[0].to(device)

    with torch.no_grad():
        _ = model(warmup_x)

    if device.type == "cuda":
        torch.cuda.synchronize()

    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            output = model(x)
            logits = logits_of(output)

            if device.type == "cuda":
                torch.cuda.synchronize()

            elapsed += time.perf_counter() - start

            predictions.extend(
                logits.argmax(1).cpu().tolist()
            )
            ys.extend(y.tolist())

            total_images += len(y)

    if total_images == 0:
        raise ValueError("No images were evaluated.")

    labels = list(range(len(CLASS_NAMES)))

    precision, recall, f1, _ = precision_recall_fscore_support(
        ys,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    metrics = {
        "model": name,
        "accuracy": accuracy_score(ys, predictions),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "inference_ms_per_image": (
            1000 * elapsed / total_images
        ),
    }

    report = classification_report(
        ys,
        predictions,
        labels=labels,
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True,
    )

    cm = confusion_matrix(
        ys,
        predictions,
        labels=labels,
    )

    return metrics, report, cm


def run_model(
    name,
    train_loader,
    val_loader,
    test_loader,
    epochs_feature=5,
    epochs_finetune=5,
):
    # Reset random seeds for reproducibility.
    set_seed(SEED)

    if train_loader.generator is not None:
        train_loader.generator.manual_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nStarting model: {name}")
    print(f"Device: {device}")

    # Build pretrained model.
    model = build_model(name, pretrained=True)

    # Phase 1: Feature Extraction.
    print("\nStarting Feature Extraction...")

    freeze_backbone(model, name)

    training_start = time.perf_counter()

    model, history_feature, feature_best_acc, feature_state = (
        train_phase(
            model,
            name,
            train_loader,
            val_loader,
            device,
            epochs_feature,
            1e-3,
            "feature",
        )
    )

    # Phase 2: Fine-Tuning.
    print("\nStarting Fine-Tuning...")

    # Continue from the best feature-extraction checkpoint.
    model.load_state_dict(feature_state)

    unfreeze_last_stage(model, name)

    model, history_finetune, finetune_best_acc, finetune_state = (
        train_phase(
            model,
            name,
            train_loader,
            val_loader,
            device,
            epochs_finetune,
            1e-4,
            "finetune",
        )
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    training_seconds = time.perf_counter() - training_start

    # Select the best phase using validation accuracy only.
    if feature_best_acc > finetune_best_acc:
        model.load_state_dict(feature_state)
        selected_phase = "feature"
        selected_val_accuracy = feature_best_acc
    else:
        model.load_state_dict(finetune_state)
        selected_phase = "finetune"
        selected_val_accuracy = finetune_best_acc

    # Final held-out test evaluation.
    print("\nRunning final test evaluation...")

    metrics, report, cm = evaluate(
        model,
        name,
        test_loader,
        device,
    )

    metrics["training_seconds"] = training_seconds

    metrics["parameter_count"] = sum(
        p.numel() for p in model.parameters()
    )

    metrics["best_phase"] = selected_phase
    metrics["best_validation_accuracy"] = selected_val_accuracy

    # Save model checkpoint.
    model_dir = MODELS_DIR / name
    model_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = model_dir / "best_model_v2.pth"

    torch.save(model.state_dict(), checkpoint)

    metrics["model_size_mb"] = (
        checkpoint.stat().st_size / (1024 ** 2)
    )

    # Save metrics and reports.
    metrics_dir = RESULTS_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    history = history_feature + history_finetune

    pd.DataFrame(history).to_csv(
        metrics_dir / f"{name}_history_v2.csv",
        index=False,
    )

    pd.DataFrame([metrics]).to_csv(
        metrics_dir / f"{name}_metrics_v2.csv",
        index=False,
    )

    pd.DataFrame(report).T.to_csv(
        metrics_dir / f"{name}_classification_report_v2.csv"
    )

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        metrics_dir / f"{name}_confusion_matrix_v2.csv"
    )

    print("\nTraining completed.")
    print("Selected phase:", selected_phase)
    print("Best validation accuracy:", selected_val_accuracy)
    print("Test accuracy:", metrics["accuracy"])
    print("Test macro F1:", metrics["f1_macro"])
    print("Training time:", training_seconds)
    print("Inference ms/image:", metrics["inference_ms_per_image"])
    print("Saved checkpoint:", checkpoint)

    return model, metrics, report, cm, device
