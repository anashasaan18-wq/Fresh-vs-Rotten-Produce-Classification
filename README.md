# Fresh vs Rotten Produce Classification

A six-class image-classification project comparing two from-scratch baselines (MLP and Custom CNN) with six pretrained CNN architectures. The project includes data analysis, stratified splits, OpenCV CLAHE preprocessing, feature extraction, fine-tuning, evaluation, Grad-CAM, and an optional local FastAPI + Streamlit demo.

## Dataset and classes

Classes: `fresh_apple`, `fresh_banana`, `fresh_orange`, `rotten_apple`, `rotten_banana`, `rotten_orange`.

The labeled data are split into 740 train, 159 validation, and 159 held-out test images (seed 42). The 453 external images have no labels and are not used to calculate evaluation metrics.

Original images are not overwritten. Resize, normalization, augmentation, and CLAHE are applied at load time.

## Project layout

- `data/`: dataset manifests, metadata, and CSV files. Raw image folders are distributed separately.
- `notebooks/`: the five notebooks included in this repository.
- `src/`: reusable data, model, training, evaluation, split, and Grad-CAM code.
- `models/`: selected saved model checkpoints.
- `results/`: metrics, plots, and Grad-CAM images.
- `src/api.py`, `app/streamlit_app.py`: optional local inference service and UI.

## Environment setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PyTorch installation fails, install a matching CPU or CUDA build of `torch` and `torchvision` from the official PyTorch website.

## Run order

1. `01_Data_Analysis_and_Baselines.ipynb` — EDA, data checks, MLP and Custom CNN.
2. `02_MobileNetV2.ipynb` — MobileNetV2 transfer learning.
3. `08_Final_Comparison_GradCAM.ipynb` — final comparison and explainability using available model results.
4. `09_Bonus_FastAPI_Streamlit.ipynb` — API and frontend demonstration.
5. `10_ResNet50_Quantization_PTQ.ipynb` — ResNet50 post-training quantization experiment.

The repository includes selected notebooks and checkpoints. Other team members' training notebooks are not included.

## Metrics and artifacts

The comparison includes accuracy, macro precision, macro recall, macro F1, parameter count, checkpoint size, training duration, and inference latency.

Inference timing is hardware-dependent; compare models on the same machine and note the device used.

## Explainability

Grad-CAM is generated to visualize image regions that influence model predictions.

## Bonus: FastAPI backend + Streamlit front end

Run the backend from the project root:

```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Swagger UI: `http://127.0.0.1:8000/docs`

Run the frontend in another terminal:

```powershell
streamlit run app/streamlit_app.py
```

## Team roles

See `docs/TEAM_ROLES.md`.

## Dataset policy

Raw image folders are not included in this Git repository. The original local files remain on the developer's machine and can be supplied separately when needed.