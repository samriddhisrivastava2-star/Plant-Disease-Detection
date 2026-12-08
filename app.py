
from pathlib import Path
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# File locations
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "plant_disease_model.keras"
LABEL_PATH = BASE_DIR / "model" / "class_names.json"

IMG_SIZE = (160, 160)

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 Plant Disease Detection System")

st.write(
    "Upload a clear image of a single plant leaf "
    "to predict its disease category."
)

# Check model files
if not MODEL_PATH.exists() or not LABEL_PATH.exists():
    st.error("Model files are missing. Check the model folder.")
    st.stop()

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    return model, labels

try:
    model, class_names = load_artifacts()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

uploaded = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")

        st.image(
            image,
            caption="Uploaded leaf image",
            width="stretch"
        )

        resized = image.resize(IMG_SIZE)
        array = np.asarray(resized, dtype=np.float32)

        # Same preprocessing used during training
        array = tf.keras.applications.mobilenet_v2.preprocess_input(
            array
        )

        probabilities = model.predict(
            np.expand_dims(array, axis=0),
            verbose=0
        )[0]

        if len(probabilities) != len(class_names):
            st.error("Model output and class labels do not match.")
            st.stop()

        best_index = int(np.argmax(probabilities))
        confidence = float(probabilities[best_index])

        predicted_label = (
            class_names[best_index]
            .replace("___", " — ")
            .replace("_", " ")
        )

        st.subheader("Prediction")
        st.success(f"Predicted class: {predicted_label}")
        st.metric("Model confidence", f"{confidence:.1%}")

        st.subheader("Top 3 Predictions")

        top_indices = np.argsort(probabilities)[::-1][:3]

        for idx in top_indices:
            label = (
                class_names[int(idx)]
                .replace("___", " — ")
                .replace("_", " ")
            )

            score = float(probabilities[int(idx)])

            st.write(f"{label}: {score:.1%}")
            st.progress(score)

        st.caption(
            "Educational prototype only. Predictions are not "
            "professional agricultural diagnoses."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
