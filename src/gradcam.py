from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

try:
    from .config import (
        IMAGE_SIZE,
        CLASS_NAMES,
        RESULTS_DIR,
        MODELS_DIR,
    )
    from .models import build_model
except ImportError:
    from config import (
        IMAGE_SIZE,
        CLASS_NAMES,
        RESULTS_DIR,
        MODELS_DIR,
    )
    from models import build_model


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def target_layer(model, name):
    """Return the final feature layer used for Grad-CAM."""

    layers = {
        "ResNet50": lambda: model.layer4[-1],
        "InceptionV3": lambda: model.Mixed_7c,
        "VGG16": lambda: model.features[-1],
        "DenseNet121": lambda: model.features.denseblock4,
        "MobileNetV2": lambda: model.features[-1],
        "EfficientNetB0": lambda: model.features[-1],
    }

    if name not in layers:
        raise ValueError(f"Unsupported model: {name}")

    return layers[name]()


def preprocess_image(image):
    """Apply the same CLAHE and normalization used during training."""

    image_array = np.array(image.convert("RGB"))

    lab = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2LAB
    )

    lightness, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_lightness = clahe.apply(lightness)

    enhanced_lab = cv2.merge((
        enhanced_lightness,
        a,
        b
    ))

    enhanced_rgb = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    return Image.fromarray(enhanced_rgb)


def make_gradcam(
    model_name,
    image_path,
    true_label=None,
    checkpoint=None,
    device=None
):
    """
    Generate Grad-CAM visualization for one image.

    Returns prediction information and the saved visualization path.
    """

    if model_name not in CLASS_NAMES and model_name not in [
        "ResNet50",
        "InceptionV3",
        "VGG16",
        "DenseNet121",
        "MobileNetV2",
        "EfficientNetB0",
    ]:
        raise ValueError(f"Unsupported model: {model_name}")

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if true_label is not None:
        true_label = int(true_label)

        if not 0 <= true_label < len(CLASS_NAMES):
            raise ValueError(
                f"true_label must be between 0 and {len(CLASS_NAMES) - 1}"
            )

    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Locate the trained checkpoint.
    if checkpoint is None:
        candidates = [
            MODELS_DIR / model_name / "best_model_v2.pth",
            MODELS_DIR / model_name / "best_model.pth",
        ]

        checkpoint = next(
            (path for path in candidates if path.exists()),
            None
        )
    else:
        checkpoint = Path(checkpoint)

    if checkpoint is None or not checkpoint.exists():
        raise FileNotFoundError(
            f"No trained checkpoint found for {model_name}. "
            "Train the model before generating Grad-CAM."
        )

    # Build and load the model.
    model = build_model(
        model_name,
        pretrained=False
    )

    state = torch.load(
        checkpoint,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state)
    model.to(device)
    model.eval()

    layer = target_layer(model, model_name)

    activations = []
    gradients = []

    def forward_hook(module, inputs, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError(
                "Grad-CAM target layer must return a Tensor."
            )

        activations.append(output)

        # Capture gradients directly from the activation tensor.
        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    hook = layer.register_forward_hook(forward_hook)

    try:
        with Image.open(image_path) as source:
            original_image = source.convert("RGB")

        processed_image = preprocess_image(original_image)

        transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                IMAGENET_MEAN,
                IMAGENET_STD
            )
        ])

        x = transform(processed_image)
        x = x.unsqueeze(0).to(device)

        model.zero_grad(set_to_none=True)

        # Forward pass.
        output = model(x)

        logits = (
            output.logits
            if hasattr(output, "logits")
            else output
        )

        predicted_class = int(
            logits.argmax(dim=1).item()
        )

        confidence = float(
            torch.softmax(logits, dim=1)[0, predicted_class].item()
        )

        # Backward pass for the predicted class.
        score = logits[0, predicted_class]
        score.backward()

        if not activations or not gradients:
            raise RuntimeError(
                "Grad-CAM failed to capture activations or gradients."
            )

        activation = activations[-1].detach()
        gradient = gradients[-1].detach()

        if activation.ndim != 4:
            raise RuntimeError(
                f"Expected 4D activations, got {activation.shape}"
            )

        # Calculate channel importance weights.
        weights = gradient.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = F.relu(
            (weights * activation).sum(
                dim=1,
                keepdim=True
            )
        )

        cam = F.interpolate(
            cam,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0].cpu().numpy()

        # Normalize heatmap.
        cam_min = cam.min()
        cam_max = cam.max()

        cam = (
            (cam - cam_min) /
            (cam_max - cam_min + 1e-8)
        )

        # Original image for visualization.
        rgb = np.array(
            original_image.resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )
        ).astype(np.float32) / 255.0

        heatmap = plt.get_cmap("jet")(cam)[..., :3]

        overlay = np.clip(
            0.55 * rgb + 0.45 * heatmap,
            0,
            1
        )

        predicted_name = CLASS_NAMES[predicted_class]

        true_name = (
            CLASS_NAMES[true_label]
            if true_label is not None
            else "Unknown"
        )

        if true_label is None:
            status = "Label unavailable"
        elif predicted_class == true_label:
            status = "Correct prediction"
        else:
            status = "Incorrect prediction"

        # Save visualization.
        output_dir = (
            RESULTS_DIR / "gradcam" / model_name
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = (
            output_dir /
            f"{image_path.stem}_gradcam.png"
        )

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(15, 5)
        )

        axes[0].imshow(rgb)
        axes[0].set_title(
            f"Original\nTrue: {true_name}"
        )

        axes[1].imshow(heatmap)
        axes[1].set_title("Grad-CAM Heatmap")

        axes[2].imshow(overlay)
        axes[2].set_title(
            f"Predicted: {predicted_name}\n"
            f"Confidence: {confidence:.2%}\n"
            f"{status}"
        )

        for axis in axes:
            axis.axis("off")

        plt.tight_layout()

        plt.savefig(
            output_path,
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

        return {
            "model": model_name,
            "predicted_class": predicted_class,
            "predicted_name": predicted_name,
            "confidence": confidence,
            "true_label": true_label,
            "true_name": true_name,
            "status": status,
            "output_path": output_path,
        }

    finally:
        hook.remove()
