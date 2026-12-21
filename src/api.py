"""
Fresh vs Rotten Produce - FastAPI inference service.

Run from the project root:
    py -3.13 -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
"""

import io
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms

from src.config import CLASS_NAMES, IMAGE_SIZE, MODELS_DIR
from src.models import build_model


# Logging


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fresh_rotten_api")


# FastAPI Application


app = FastAPI(
    title="Fresh vs Rotten Produce API",
    version="1.2.0",
    description="Six-class fruit freshness classifier.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Configuration


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_NAMES = [
    "MobileNetV2",
    "EfficientNetB0",
    "ResNet50",
    "DenseNet121",
    "VGG16",
    "InceptionV3",
]

_loaded_models = {}

MAX_FILE_SIZE = 12 * 1024 * 1024

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/bmp",
}


# Image Preprocessing


def get_image_transform(model_name: str):
    """
    Create the input transform for the selected architecture.
    InceptionV3 requires 299x299 images.
    Other models use the shared IMAGE_SIZE configuration.
    """

    if model_name == "InceptionV3":
        target_size = 299
    else:
        target_size = IMAGE_SIZE

    return transforms.Compose([
        transforms.Resize((target_size, target_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def preprocess_image(
    image: Image.Image,
    model_name: str
) -> torch.Tensor:
    """
    Apply RGB conversion, CLAHE preprocessing,
    resizing, and ImageNet normalization.
    """

    image = image.convert("RGB")

    # RGB -> LAB
    rgb_array = np.array(image)

    lab_array = cv2.cvtColor(
        rgb_array,
        cv2.COLOR_RGB2LAB,
    )

    l_channel, a_channel, b_channel = cv2.split(
        lab_array
    )

    # Apply CLAHE to the L channel
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    l_channel = clahe.apply(l_channel)

    processed_array = cv2.merge([
        l_channel,
        a_channel,
        b_channel,
    ])

    # LAB -> RGB
    processed_array = cv2.cvtColor(
        processed_array,
        cv2.COLOR_LAB2RGB,
    )

    processed_image = Image.fromarray(
        processed_array
    )

    transform = get_image_transform(model_name)

    tensor = transform(processed_image)

    return tensor.unsqueeze(0).to(DEVICE)

# Checkpoint Management


def checkpoint_path(model_name: str):
    """
    Find the latest available checkpoint.
    """

    folder = MODELS_DIR / model_name

    candidates = [
        folder / "best_model_v2.pth",
        folder / "best_model.pth",
    ]

    for path in candidates:
        if path.is_file():
            return path

    return None


def get_trained_models():
    """
    Return checkpoint availability for each architecture.
    """

    return {
        name: checkpoint_path(name) is not None
        for name in MODEL_NAMES
    }


# Model Loading


def load_model(model_name: str):
    """
    Load a trained model once and reuse it.
    """

    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    # Reuse an already loaded model
    if model_name in _loaded_models:
        return _loaded_models[model_name]

    checkpoint = checkpoint_path(model_name)

    if checkpoint is None:
        raise FileNotFoundError(
            f"No trained checkpoint found for {model_name}. "
            "Train this model notebook first."
        )

    logger.info(
        "Loading %s from %s",
        model_name,
        checkpoint,
    )

    # Match src/models.py signature:
    # build_model(model_name, pretrained=True)
    model = build_model(
        model_name,
        pretrained=False,
    )

    state = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True,
    )

    # Support different checkpoint formats
    if isinstance(state, dict):

        if "model_state_dict" in state:
            state = state["model_state_dict"]

        elif "state_dict" in state:
            state = state["state_dict"]

    model.load_state_dict(state)

    model.to(DEVICE)
    model.eval()

    _loaded_models[model_name] = model

    logger.info(
        "%s loaded successfully on %s",
        model_name,
        DEVICE,
    )

    return model


# Load all available trained checkpoints once when the API starts.
# Missing checkpoints are logged and remain unavailable through /models.
@app.on_event("startup")
def preload_available_models():
    available = [name for name in MODEL_NAMES if checkpoint_path(name) is not None]
    if not available:
        logger.warning("No trained model checkpoints were found at startup.")
        return

    for model_name in available:
        try:
            load_model(model_name)
        except Exception:
            logger.exception("Failed to preload %s; it will remain unavailable.", model_name)


# API Endpoints


@app.get("/")
def root():
    return {
        "message": "Fresh vs Rotten Produce API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "trained_models": get_trained_models(),
    }


@app.get("/models")
def models():

    trained = get_trained_models()

    return {
        "models": MODEL_NAMES,
        "trained": trained,
        "available_models": [
            name
            for name, available in trained.items()
            if available
        ],
    }



# Prediction Endpoint


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Query(
        default="MobileNetV2"
    ),
):

    # Validate model name
    if model_name not in MODEL_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model: {model_name}",
        )

    # Validate file type
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPG, PNG, WEBP, or BMP image.",
        )

    # Read uploaded file
    raw = await file.read()

    if not raw:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(raw) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 12 MB limit.",
        )

    # Decode image
    try:
        image = Image.open(
            io.BytesIO(raw)
        )

        image.load()
        image = image.convert("RGB")

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file.",
        )

    # Load selected model
    try:

        model = load_model(model_name)

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:

        logger.exception(
            "Model loading failed: %s",
            model_name,
        )

        raise HTTPException(
            status_code=500,
            detail=f"Could not load model: {error}",
        )

    # Run prediction
    try:

        input_tensor = preprocess_image(
            image,
            model_name,
        )

        with torch.inference_mode():

            output = model(input_tensor)

            # Handle models returning an output object
            if hasattr(output, "logits"):
                logits = output.logits
            else:
                logits = output

            probabilities = torch.softmax(
                logits,
                dim=1,
            )[0]

        # Get top predictions
        top_values, top_indices = torch.topk(
            probabilities,
            k=min(3, len(CLASS_NAMES)),
        )

        top3 = [
            {
                "class": CLASS_NAMES[int(index)],
                "confidence": float(value),
            }
            for value, index in zip(
                top_values,
                top_indices,
            )
        ]

        result = {
            "model": model_name,
            "prediction": top3[0]["class"],
            "confidence": top3[0]["confidence"],
            "top3": top3,
        }

        logger.info(
            "Prediction successful: %s -> %s",
            model_name,
            result["prediction"],
        )

        return result

    except Exception as error:

        logger.exception(
            "Prediction failed for model %s",
            model_name,
        )

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {error}",
        )


# Application Startup


@app.on_event("startup")
async def startup_event():

    logger.info(
        "Fresh vs Rotten Produce API started."
    )

    logger.info(
        "Device: %s",
        DEVICE,
    )

    logger.info(
        "Models directory: %s",
        MODELS_DIR,
    )


