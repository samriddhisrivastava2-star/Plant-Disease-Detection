# 🌿 Plant Disease Detection

A deep-learning project that classifies plant-leaf images into 38 categories using **MobileNetV2 transfer learning** and provides predictions through a **Streamlit** web app.

## Features

- Upload JPG, JPEG, or PNG leaf images.
- Predict one of 38 plant/disease categories.
- Display the model confidence and top three predictions.
- Use a pre-trained MobileNetV2 feature extractor.

## Project structure

```text
Plant-Disease-Detection/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── model/
│   ├── plant_disease_model.keras
│   └── class_names.json
└── dataset/                     # Not included; add locally to retrain
    ├── Apple___healthy/
    ├── Apple___Black_rot/
    └── ...
```

## Requirements

- Python 3.10 or 3.11 recommended
- pip
- Internet connection during first-time dependency installation and, if retraining, to download MobileNetV2 ImageNet weights

## Run the application

### 1. Clone the repository

```bash
git clone https://github.com/samriddhisrivastava2-star/Plant-Disease-Detection.git
cd Plant-Disease-Detection
```

### 2. Create and activate a virtual environment

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start Streamlit

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

## Retrain the model (optional)

The trained model is already included in `model/`, so you do not need the dataset to run the web app.

To train again, place your dataset inside `dataset/`, with one folder per class:

```text
dataset/
├── Apple___healthy/
│   ├── image_001.jpg
│   └── image_002.jpg
├── Apple___Black_rot/
│   ├── image_001.jpg
│   └── image_002.jpg
└── ...
```

Then run:

```bash
python train.py
```

The script creates an 80/20 training/validation split and saves the updated model and class labels in `model/`.

## Model details

- Architecture: MobileNetV2 (`include_top=False`)
- Transfer learning weights: ImageNet
- Input image size: 160 × 160 RGB
- Output: softmax probabilities over the class folders
- Training split: 80% training / 20% validation

## Important note

This is an educational image-classification prototype. Predictions may be incorrect and should not replace advice from a qualified agricultural expert. Model confidence is not a guarantee of correctness.

## Project information

- Project: Plant Disease Detection
- University: Gautam Buddha University
- Course: B.Tech – Computer Science and Engineering (Artificial Intelligence)
- Academic session: 2026–2027
