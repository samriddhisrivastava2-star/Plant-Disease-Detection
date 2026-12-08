# Plant Disease Detection System (Deep Learning)

A B.Tech-level image-classification project. It uses transfer learning with
MobileNetV2 (a CNN architecture) to classify plant-leaf images into the classes
present in the training dataset. A Streamlit app provides a simple upload interface.

## 1. Features

- Leaf image upload (JPG, JPEG, PNG)
- CNN-based image classification using MobileNetV2
- Top-3 predicted classes and confidence scores
- Training/validation accuracy and loss reported by Keras
- Simple Streamlit user interface

> Important: This is an educational prototype. It predicts only among the classes
> represented in the dataset. It is not a professional agricultural diagnosis tool.

## 2. Tools and libraries

- Python
- TensorFlow / Keras
- MobileNetV2 (transfer learning)
- NumPy and Pillow
- Streamlit

## 3. Project structure

```text
Plant_Disease_Detection/
├── dataset/
│   ├── train/
│   │   ├── Apple___healthy/
│   │   └── ...
│   └── validation/
│       ├── Apple___healthy/
│       └── ...
├── model/
│   ├── class_names.json       # created by train.py
│   └── plant_disease_model.keras  # created by train.py
├── train.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 4. Dataset setup

Use the **PlantVillage** leaf-image dataset (for example, the PlantVillage dataset
available through Kaggle or another legitimate academic dataset host).

1. Download the dataset and read its licence/usage terms.
2. Arrange images into class folders under `dataset/train/` and `dataset/validation/`.
3. Keep the exact same class-folder names in both locations.
4. Split images into training and validation sets before training. A common starting
   split is 80% training and 20% validation. Keep images from the same original
   source/group together where possible to reduce data leakage.
5. Do not put the same image in both splits.

Example:

```text
dataset/
  train/
    Tomato___healthy/
    Tomato___Late_blight/
    Potato___Early_blight/
  validation/
    Tomato___healthy/
    Tomato___Late_blight/
    Potato___Early_blight/
```

The example names are illustrative. Your actual folders determine the classes.

## 5. Installation

Use Python 3.10 or 3.11 in a virtual environment.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

## 6. Train the model

After arranging the dataset:

```bash
python train.py
```

The script saves:
- `model/plant_disease_model.keras`
- `model/class_names.json`

It also prints validation accuracy. Accuracy depends on the dataset split,
class balance, image quality, and training setup; do not claim a result before
running the experiment.

## 7. Run the web application

```bash
streamlit run app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`.

## 8. How the system works

1. The user uploads a leaf image.
2. The image is converted to RGB and resized to 224 × 224 pixels.
3. MobileNetV2 extracts visual features.
4. Global average pooling and a dense softmax layer produce class probabilities.
5. The app displays the highest-probability class and top-3 predictions.

## 9. Evaluation and report

For your project report, record the values from your actual run:
- Training accuracy
- Validation accuracy
- Training loss
- Validation loss
- Per-class precision, recall and F1-score (recommended extension)
- Confusion matrix (recommended extension)

Do not write invented accuracy values. For a stronger evaluation, use a separate
test set that was not used for training or model selection.

## 10. Possible future enhancements

- Add a separate test-set evaluation and confusion matrix.
- Fine-tune the final MobileNetV2 layers after the initial training stage.
- Add Grad-CAM visual explanations.
- Add more plant species and disease classes.
- Add treatment guidance only from verified agricultural sources and show uncertainty.

## 11. Viva preparation

**Q1. What is deep learning?**  
Deep learning is a branch of machine learning that uses multi-layer neural networks
to learn patterns from data.

**Q2. What is CNN?**  
A Convolutional Neural Network is a neural network commonly used to learn spatial
features from images.

**Q3. Why use MobileNetV2?**  
It is a lightweight CNN architecture designed to provide efficient image feature
extraction, making it suitable for transfer learning.

**Q4. What is transfer learning?**  
Transfer learning reuses knowledge from a model trained on a large dataset and
adapts it to a new task.

**Q5. What does softmax do?**  
Softmax converts output scores into class probabilities that sum to one.

**Q6. Why split data into training and validation sets?**  
Training data is used to learn model parameters; validation data helps monitor
performance on unseen examples during development.


