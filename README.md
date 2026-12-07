# Chili Plant Disease Classification

Deep learning system that identifies diseases in chili plant leaves from photos, built during an internship. It classifies a leaf into one of **5 conditions** and gives care recommendations through a Streamlit web app.

| Class | Description |
|---|---|
| `healthy` | No visible disease |
| `leaf curl` | Curling / deformed leaves (often viral) |
| `leaf spot` | Fungal or bacterial spots |
| `whitefly` | Whitefly infestation |
| `yellowish` | Yellowing (nutrient deficiency or stress) |

## Results (test set)

**Accuracy: 94%** (ResNet18, ImageNet-pretrained)

| Class | F1-score |
|---|---|
| healthy | 0.89 |
| leaf curl | 0.87 |
| leaf spot | 1.00 |
| whitefly | 1.00 |
| yellowish | 0.95 |

Confusion matrices, loss curves and the per-class reports are in `outputs/exp_chili/`.

## How it works

`chili_plant_disease.py` is the main pipeline:
1. **Dataset:** loads images from `Chili_Plant_Disease/{train,val,test}/<class>/`.
2. **Model:** choose either a small custom CNN or **ResNet18** (transfer learning from ImageNet, optional).
3. **Training:** data augmentation, early stopping, with the best checkpoint saved to `artifacts/best.pt`.
4. **Colour analysis:** extracts per-image colour features (such as the green ratio) to show how each disease changes leaf colour (`color_features.csv`, `green_ratio_by_class.png`).
5. **Evaluation:** classification reports and confusion matrices for the validation and test sets.

Other files:
- `chili_simple.py`: a lightweight baseline using hand-crafted colour features + Random Forest (no deep learning).
- `streamlit_app.py`: web app. Upload a leaf photo to get the predicted disease, the confidence and recommendations.
- `chili_ml_pipeline.ipynb`: exploratory notebook.

## Dataset

500 images: 400 train, 50 validation, 50 test, balanced across the 5 classes.

## Run

Works on **Windows, macOS and Linux**. An NVIDIA GPU is used automatically if available; otherwise it runs on the CPU.

```bash
pip install -r requirements.txt

# Train (ResNet18, pretrained)
python chili_plant_disease.py train --model resnet18

# Predict a single image
python chili_plant_disease.py predict --image path/to/leaf.jpg

# Web app (uses the trained model in outputs/exp_chili)
streamlit run streamlit_app.py

# Simple colour-feature + Random Forest baseline
python chili_simple.py train
```

Run the commands from the project folder. Useful options: `--model small|resnet18`, `--no_pretrained`, `--epochs 25`, `--batch_size 32`, `--lr 1e-3`, `--image_size 224`.

A trained model (`outputs/exp_chili/artifacts/best.pt`) is included, so the web app works without retraining.
