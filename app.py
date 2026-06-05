import pickle
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

MODEL_PATH = Path(__file__).parent / "model.pkl"
CLASS_NAMES = ["Mask", "No Mask"]


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(f"Model file not found at {MODEL_PATH}")
        return None

    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)

    return model


def preprocess_image(image: Image.Image, target_size=(128, 128)):
    image = image.convert("RGB")
    image = image.resize(target_size)
    array = np.array(image).astype(np.float32) / 255.0
    return np.expand_dims(array, axis=0)


def predict(image: Image.Image, model):
    tensor = preprocess_image(image)
    predictions = model.predict(tensor, verbose=0)
    predictions = np.asarray(predictions).squeeze()

    if predictions.ndim == 0:
        score = float(predictions)
        label = CLASS_NAMES[0] if score >= 0.5 else CLASS_NAMES[1]
        probabilities = [score, 1.0 - score]
    elif predictions.shape[-1] == 2:
        probabilities = predictions.tolist()
        label_index = int(np.argmax(probabilities))
        label = CLASS_NAMES[label_index]
        score = float(probabilities[label_index])
    else:
        label = CLASS_NAMES[0] if predictions[0] >= 0.5 else CLASS_NAMES[1]
        score = float(predictions[0])
        probabilities = [score, 1.0 - score]

    return label, score, probabilities


def main():
    st.set_page_config(page_title="Mask Detection", page_icon="😷", layout="centered")

    st.title("Mask Detection Web App")
    st.write(
        "Upload an image or use your camera to detect whether someone is wearing a mask. "
        "This app uses a Keras model saved in `model.pkl` and classifies images into `Mask` or `No Mask`."
    )

    model = load_model()
    if model is None:
        return

    col1, col2 = st.columns([1, 1])

    with col1:
        uploaded_file = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
        else:
            image = None

    with col2:
        camera_image = st.camera_input("Or take a picture with your camera")
        if camera_image is not None:
            image = Image.open(camera_image)

    if image is not None:
        st.image(image, caption="Input image", use_column_width=True)

        label, score, probabilities = predict(image, model)

        st.markdown("### Prediction")
        st.write(f"**Label:** {label}")
        st.write(f"**Confidence:** {score * 100:.2f}%")

        st.divider()
        st.markdown("### Class probabilities")
        st.write(
            {
                CLASS_NAMES[0]: f"{probabilities[0] * 100:.2f}%",
                CLASS_NAMES[1]: f"{probabilities[1] * 100:.2f}%",
            }
        )

    else:
        st.info("Upload an image or use the camera to start mask detection.")


if __name__ == "__main__":
    main()
