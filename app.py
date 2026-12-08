"""Streamlit interface for the trained plant disease classifier."""
from pathlib import Path
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path("model/plant_disease_model.keras")
LABEL_PATH = Path("model/class_names.json")
IMG_SIZE = (160,160)

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿", layout="centered")
st.title("🌿 Plant Disease Detection System")
st.write(
    "Upload a clear image of a single plant leaf. The trained model will predict "
    "the closest class it learned from the dataset."
)

if not MODEL_PATH.exists() or not LABEL_PATH.exists():
    st.warning(
        "The trained model is not available yet. Follow the dataset and training "
        "steps in README.md, then run `python train.py`."
    )
    st.stop()

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABEL_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    return model, labels

model, class_names = load_artifacts()
uploaded = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded leaf image", use_container_width=True)
    resized = image.resize(IMG_SIZE)
    array = np.asarray(resized, dtype=np.float32)
    probabilities = model.predict(np.expand_dims(array, axis=0), verbose=0)[0]
    best_index = int(np.argmax(probabilities))
    confidence = float(probabilities[best_index])

    st.subheader("Prediction")
    st.success(f"Predicted class: **{class_names[best_index].replace('___', ' — ').replace('_', ' ')}**")
    st.metric("Model confidence", f"{confidence:.1%}")
    st.caption(
        "This is an educational image-classification result, not a confirmed "
        "plant-health diagnosis. Image quality and dataset coverage affect reliability."
    )

    st.subheader("Top predictions")
    top_indices = np.argsort(probabilities)[::-1][:min(3, len(class_names))]
    for idx in top_indices:
        label = class_names[int(idx)].replace("___", " — ").replace("_", " ")
        st.write(f"{label}: {probabilities[int(idx)]:.1%}")
        st.progress(float(probabilities[int(idx)]))
