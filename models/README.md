# Saved model artifacts

This directory is for trained model checkpoints, not Jupyter notebooks.

After successful training, the project writes:
- `models/MobileNetV2/best_model.pth`
- `models/EfficientNetB0/best_model.pth`
- `models/ResNet50/best_model.pth`
- `models/DenseNet121/best_model.pth`
- `models/VGG16/best_model.pth`
- `models/InceptionV3/best_model.pth`

The MLP and CustomCNN folders are reserved for baseline checkpoints if/when checkpoint saving is enabled. Empty folders are represented by `.gitkeep` until training creates real files. Do not place `.ipynb` files here.
