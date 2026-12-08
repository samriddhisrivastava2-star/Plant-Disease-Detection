"""Streamlit interface for the Plant Disease Detection model."""
from pathlib import Path
import json

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "plant_disease_model.keras"
LABEL_PATH = BASE_DIR / "model" / "class_names.json"
IMG_SIZE = (160, 160)

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered",
)

st.title("🌿 Plant Disease Detection")
st.write(
    "Upload a clear photo of a single plant leaf. "
    "The model will return its most likely category."
)

if not MODEL_PATH.is_file() or not LABEL_PATH.is_file():
    st.error(
        "Model files are missing. Ensure these files exist:\n"
        "- model/plant_disease_model.keras\n"
        "- model/class_names.json"
    )
    st.stop()


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    with LABEL_PATH.open("r", encoding="utf-8") as file:
        labels = json.load(file)
    if not isinstance(labels, list) or not labels:
        raise ValueError("class_names.json must contain a non-empty JSON list.")
    if model.output_shape[-1] != len(labels):
        raise ValueError(
            f"Model has {model.output_shape[-1]} outputs but "
            f"{len(labels)} class labels were provided."
        )
    return model, labels


try:
    model, class_names = load_artifacts()
except Exception as exc:
    st.error(f"Unable to load the model: {exc}")
    st.stop()

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded leaf image", use_container_width=True)

        resized = image.resize(IMG_SIZE)
        image_array = np.asarray(resized, dtype=np.float32)
        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )
        probabilities = model.predict(
            np.expand_dims(image_array, axis=0), verbose=0
        )[0]

        best_index = int(np.argmax(probabilities))
        best_label = class_names[best_index].replace("___", " — ").replace("_", " ")
        confidence = float(probabilities[best_index])

        st.subheader("Prediction")
        st.success(best_label)
        st.metric("Model confidence", f"{confidence:.1%}")

        st.subheader("Top predictions")
        top_indices = np.argsort(probabilities)[::-1][:3]
        for index in top_indices:
            label = class_names[int(index)].replace("___", " — ").replace("_", " ")
            score = float(probabilities[int(index)])
            st.write(f"**{label}** — {score:.1%}")
            st.progress(score)

        st.caption(
            "Educational prototype only. Results are predictions from an image "
            "classifier and are not a professional agricultural diagnosis."
        )
    except (UnidentifiedImageError, OSError):
        st.error("The uploaded file could not be read as an image.")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
