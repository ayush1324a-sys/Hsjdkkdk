
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os
import gdown
from PIL import Image

st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="wide"
)

MODEL_ID = "1oOWgnBHFkOPvkoHuz4cGkRe9LLifwfyq"
CLASS_ID = "1QadHfUPpsvW6o9jK01S71mB5vAQdmfOV"

MODEL_PATH = "best_model.keras"
CLASS_PATH = "class_names.json"


@st.cache_resource
def load_files():

    if not os.path.exists(MODEL_PATH):
        gdown.download(
            id=MODEL_ID,
            output=MODEL_PATH,
            quiet=False
        )

    if not os.path.exists(CLASS_PATH):
        gdown.download(
            id=CLASS_ID,
            output=CLASS_PATH,
            quiet=False
        )

    with open(CLASS_PATH, "r") as f:
        classes = json.load(f)

    if isinstance(classes, dict):
        classes = classes.get(
            "class_names",
            classes.get("classes", classes)
        )

    if isinstance(classes, dict):
        classes = [
            classes[k] for k in sorted(
                classes,
                key=lambda x: int(x) if str(x).isdigit()
                else str(x)
            )
        ]

    model = tf.keras.models.load_model(MODEL_PATH)

    return model, classes


st.title("🌿 PlantCare AI")
st.subheader("AI-Based Plant Disease Identification")

st.write(
    "Upload a leaf image to identify possible "
    "plant diseases using artificial intelligence."
)

try:
    model, class_names = load_files()
    st.success("AI Model Loaded Successfully!")

    uploaded_file = st.file_uploader(
        "Upload Plant Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Plant Leaf",
            use_container_width=True
        )

        if st.button("Identify Disease"):

            shape = model.input_shape
            height = shape[1] or 224
            width = shape[2] or 224

            image = image.resize((width, height))

            img_array = np.array(image)
            img_array = img_array.astype("float32") / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(
                img_array,
                verbose=0
            )

            scores = np.asarray(prediction).reshape(-1)

            if len(scores) != len(class_names):
                st.error("Model output and class names do not match.")
            else:
                if np.any(scores < 0) or not np.isclose(
                    np.sum(scores), 1.0, atol=0.01
                ):
                    exp_scores = np.exp(scores - np.max(scores))
                    scores = exp_scores / np.sum(exp_scores)

                index = int(np.argmax(scores))
                confidence = float(scores[index]) * 100

                st.success("Identification Complete!")

                st.markdown("### 🌱 Prediction")
                st.header(str(class_names[index]))

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

except Exception as e:
    st.error("Unable to load or run the model.")
    st.exception(e)
    
    
