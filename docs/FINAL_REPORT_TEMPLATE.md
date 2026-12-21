# Fresh vs Rotten Produce — Final Report

> **Report status:** Draft prepared from the metrics and result files currently available in the project package. Replace every `[TO BE CONFIRMED]` item before submission. Do not treat the unlabeled external images as an evaluated test set.

## Abstract

This project develops a six-class computer-vision classifier to distinguish fresh and rotten apples, bananas, and oranges. The labeled dataset contains 1,058 images across `fresh_apple`, `fresh_banana`, `fresh_orange`, `rotten_apple`, `rotten_banana`, and `rotten_orange`. A separate set of 453 unlabeled external images is reserved for inference and is not included in the reported supervised evaluation.

The experiments compare two baselines (MLP and a Custom CNN) with six transfer-learning architectures: MobileNetV2, EfficientNetB0, ResNet50, DenseNet121, VGG16, and InceptionV3. In the currently recorded comparison, ResNet50 achieved the highest held-out test accuracy and macro F1 (both 1.0000). This result is based on 159 test images and should be interpreted in light of the relatively small dataset; further testing on independent data is recommended.

## Dataset and EDA

The labeled dataset contains 1,058 images. The project uses six fruit-condition classes: fresh and rotten variants of apple, banana, and orange. The supplied external set contains 453 unlabeled images and is kept separate for inference only.

The analysis notebook and results package include representative image samples, class-distribution plots, and dataset checks. The available material does not provide a verified textual breakdown of the number of images in each class, image dimensions, file formats, or the original dataset source URL. Add those details from the dataset audit before submission:

- **Class counts:** [TO BE CONFIRMED from the class-distribution output]
- **Image dimensions and formats:** [TO BE CONFIRMED from the dataset audit]
- **Dataset source / license:** [TO BE CONFIRMED]

Suggested figures to include: `class_distribution.png`, `class_distribution_all_splits.png`, `sample_images.png`, and `representative_training_images.png`.

## Preprocessing

The documented preprocessing pipeline includes RGB image handling, resizing, ImageNet normalization, training-time augmentation, and OpenCV CLAHE. CLAHE is applied to the L channel after conversion to LAB color space. The standard transfer-learning input size is 224 × 224 pixels; InceptionV3 uses its architecture-specific 299 × 299 input size. Confirm these settings against the final run configuration before submission, especially if any notebook used a different baseline preprocessing path.

## Experimental protocol

The project documentation specifies a stratified 70/15/15 split of the labeled data, a fixed random seed of 42, and reuse of the same split manifests across models. The validation set is used for model selection, while the held-out test set is reserved for final evaluation. The recorded split sizes are 740 training, 159 validation, and 159 held-out test images (total 1,058).

The 453 unlabeled external images are not used to calculate accuracy, precision, recall, F1, or confusion matrices because ground-truth labels are unavailable.

## Baselines

The individual baseline metric files report the following results:

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Training time (s) | Inference (ms/image) | Parameters | Model size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.7170 | 0.7725 | 0.7055 | 0.7202 | 85.04 | 0.142 | 6,358,406 | 24.26 |
| Custom CNN | 0.8302 | 0.8630 | 0.8186 | 0.8262 | 107.33 | 1.901 | 619,334 | 2.37 |


## Transfer-learning models

The following values are taken from the latest versioned per-model metrics files (`*_metrics_v2.csv`) and are also consistent with the transfer-learning rows in `final_comparison.csv`.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Training time (s) | Inference (ms/image) | Parameters | Model size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV2 | 0.9811 | 0.9805 | 0.9857 | 0.9825 | 382.02 | 30.45 | 2,231,558 | 8.74 |
| EfficientNetB0 | 0.9748 | 0.9766 | 0.9766 | 0.9766 | 528.55 | 44.47 | 4,015,234 | 15.60 |
| ResNet50 | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 1,408.11 | 139.64 | 23,520,326 | 90.02 |
| DenseNet121 | 0.9497 | 0.9547 | 0.9458 | 0.9481 | 1,216.30 | 105.94 | 6,960,006 | 27.12 |
| VGG16 | 0.9560 | 0.9619 | 0.9506 | 0.9549 | 5,311.74 | 370.22 | 134,285,126 | 512.27 |
| InceptionV3 | 0.9686 | 0.9702 | 0.9718 | 0.9709 | 1,933.46 | 194.67 | 24,360,172 | 93.25 |

The recorded `best_phase` for all six transfer-learning models is `finetune`. The available summary metrics do not provide a clean, directly comparable feature-extraction-versus-fine-tuning table. If the report is expected to compare both phases separately, add those phase-specific results from the training histories or notebook outputs rather than estimating them.

## Evaluation

Evaluation uses accuracy, macro precision, macro recall, macro F1, per-class classification reports, and confusion matrices. The comparison also records parameter count, checkpoint size, training time, and inference latency. Include the per-model classification reports and confusion-matrix figures from the `metrics` and `results/figures` folders.

The current comparison identifies ResNet50 as the top measured model on the held-out split. MobileNetV2 is a smaller and faster alternative in the recorded measurements: approximately 8.74 MB and 30.45 ms/image, compared with ResNet50 at approximately 90.02 MB and 139.64 ms/image. VGG16 is the largest and slowest model in this comparison (approximately 512.27 MB and 370.22 ms/image).

Timing values are environment-dependent. Record the hardware and measurement procedure so that training and inference comparisons can be interpreted fairly.

## Explainability

Grad-CAM result images are available for MobileNetV2, EfficientNetB0, ResNet50, DenseNet121, VGG16, and InceptionV3. Insert representative overlays for both correct and incorrect predictions, where available, and identify the model, image ID, true class, and predicted class in each caption. Explain whether the highlighted regions correspond to meaningful fruit appearance or possible background/lighting cues. Do not describe a prediction as correct or incorrect unless its ground-truth label is verified.

## Discussion and limitations

- The labeled dataset is relatively small (1,058 images), so test results may not generalize to images from new sources, cameras, backgrounds, or lighting conditions.
- Class imbalance should be discussed using the verified class counts from EDA; those counts are not reproduced in the current text because they were not available in the supplied summary files.
- The 453 external images are unlabeled and therefore cannot support supervised performance claims without obtaining verified labels.
- ResNet50's perfect score on the 159-image held-out test set is promising but should be validated on a larger, independent dataset.
- There is a practical trade-off between predictive performance, checkpoint size, and latency. MobileNetV2 offers a compact, faster option, while VGG16 has substantially higher storage and inference costs.

## Team contributions

Complete the table with actual member names. The current team-role file provides member numbers and assigned architectures only.

| Member name | Assigned model / responsibility | Evidence / deliverable |
|---|---|---|
| [NAME 1] | MobileNetV2 | Notebook, checkpoint, metrics |
| [NAME 2] | EfficientNetB0 | Notebook, checkpoint, metrics |
| [NAME 3] | ResNet50 | Notebook, checkpoint, metrics |
| [NAME 4] | DenseNet121 | Notebook, checkpoint, metrics |
| [NAME 5] | VGG16 | Notebook, checkpoint, metrics |
| [NAME 6] | InceptionV3 | Notebook, checkpoint, metrics |

Shared responsibilities include data preparation, baseline experiments, final comparison, integration, and documentation. Replace the placeholders and verify the actual contribution of each member before submission.

## Reproducibility

- **Random seed:** 42 (as specified in the project protocol).
- **Split sizes:** 740 train / 159 validation / 159 held-out test.
- **Python version:** [TO BE CONFIRMED]
- **Key package versions (TensorFlow/Keras, OpenCV, NumPy, scikit-learn, FastAPI, Streamlit):** [TO BE CONFIRMED from the final environment]
- **Hardware / accelerator:** [TO BE CONFIRMED]
- **Training date and run identifiers:** [TO BE CONFIRMED]
- **Hyperparameters:** report the actual values from each model notebook/configuration; do not assume that every architecture used identical settings.

## Appendix: project artifacts

The project package includes notebooks, source code, metric CSV files, plots, confusion matrices, and Grad-CAM outputs. The README should separately explain installation, dataset placement, training/evaluation commands, and how to run the optional API and Streamlit interface.
