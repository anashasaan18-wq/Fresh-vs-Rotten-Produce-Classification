import sys

sys.path.insert(0, "src")

from models import (
    build_model,
    freeze_backbone,
    unfreeze_last_stage,
)

names = [
    "MobileNetV2",
    "EfficientNetB0",
    "ResNet50",
    "DenseNet121",
    "VGG16",
    "InceptionV3",
]

for name in names:
    print(f"\nTesting: {name}", flush=True)

    model = build_model(name, pretrained=False)

    freeze_backbone(model, name)
    unfreeze_last_stage(model, name)

    trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    total = sum(p.numel() for p in model.parameters())

    print("Total parameters:", total)
    print("Trainable parameters:", trainable)
    print("Status: OK")

    del model

print("\nAll six models passed!")
