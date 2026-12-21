import torch.nn as nn
from torchvision import models

from src.config import NUM_CLASSES


def build_model(model_name, pretrained=True):
    """
    Build one of the six supported pretrained CNN architectures.
    """

    name = model_name.lower().replace("_", "").replace("-", "")

    if name == "mobilenetv2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)

        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

    elif name == "efficientnetb0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)

        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

    elif name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)

        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, NUM_CLASSES)

    elif name == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)

        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, NUM_CLASSES)

    elif name == "vgg16":
        weights = models.VGG16_Weights.DEFAULT if pretrained else None
        model = models.vgg16(weights=weights)

        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, NUM_CLASSES)

    elif name == "inceptionv3":
        weights = models.Inception_V3_Weights.DEFAULT if pretrained else None
        model = models.inception_v3(weights=weights, aux_logits=True)

        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, NUM_CLASSES)

        if model.AuxLogits is not None:
            aux_features = model.AuxLogits.fc.in_features
            model.AuxLogits.fc = nn.Linear(aux_features, NUM_CLASSES)

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model


def freeze_backbone(model, model_name):
    """
    Freeze the feature extractor and train only the classification head.
    """

    for param in model.parameters():
        param.requires_grad = False

    name = model_name.lower().replace("_", "").replace("-", "")

    if name in ("mobilenetv2", "efficientnetb0", "vgg16", "densenet121"):
        for param in model.classifier.parameters():
            param.requires_grad = True

    elif name == "resnet50":
        for param in model.fc.parameters():
            param.requires_grad = True

    elif name == "inceptionv3":
        for param in model.fc.parameters():
            param.requires_grad = True

        if model.AuxLogits is not None:
            for param in model.AuxLogits.fc.parameters():
                param.requires_grad = True

    else:
        raise ValueError(f"Unsupported model: {model_name}")


def unfreeze_last_stage(model, model_name):
    """
    Unfreeze the final feature stage for fine-tuning.
    The classification head remains trainable.
    """

    name = model_name.lower().replace("_", "").replace("-", "")

    if name == "mobilenetv2":
        for param in model.features[-1].parameters():
            param.requires_grad = True

    elif name == "efficientnetb0":
        for param in model.features[-1].parameters():
            param.requires_grad = True

    elif name == "resnet50":
        for param in model.layer4.parameters():
            param.requires_grad = True

    elif name == "densenet121":
        # Important: features[-1] is only norm5.
        # Unfreeze the final dense block AND its final normalization layer.
        for param in model.features.denseblock4.parameters():
            param.requires_grad = True

        for param in model.features.norm5.parameters():
            param.requires_grad = True

    elif name == "vgg16":
        for param in model.features[24:].parameters():
            param.requires_grad = True

    elif name == "inceptionv3":
        for param in model.Mixed_7c.parameters():
            param.requires_grad = True

    else:
        raise ValueError(f"Unsupported model: {model_name}")

