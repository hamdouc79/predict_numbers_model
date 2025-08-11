import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="MNIST Predictor", page_icon="🔢")
st.title("🔢 MNIST – Prédiction de chiffre")


def load_model():
    return tf.keras.models.load_model("mnist_model.keras")  # ex: "mnist_mlp.keras" / "model.h5"

model = load_model()
st.success("Modèle chargé.")

# Déduire la shape attendue par le modèle
# (None, 28, 28)  -> MLP (pas de canal)
# (None, 28, 28, 1) -> CNN (canal=1)
input_shape = model.input_shape
expect_channels = 1 if len(input_shape) == 4 else None

# --- Options ---
invert = st.checkbox("Inverser les couleurs (utile si fond noir / blanc inversé)", value=False)

# --- Uploader ---
file = st.file_uploader("Choisis une image (PNG/JPG)", type=["png", "jpg", "jpeg"])

def preprocess(img_file, invert=False):
    # Ouvrir, grayscale, resize 28x28
    img = Image.open(img_file).convert("L").resize((28, 28))
    arr = np.array(img).astype("float32")

    # Inversion (optionnelle)
    if invert:
        arr = 255.0 - arr

    # Normaliser [0,1]
    arr = arr / 255.0

    # Adapter la shape au modèle
    if expect_channels == 1:       # CNN
        arr = arr[..., np.newaxis] # (28,28,1)
    # batch dimension
    arr = np.expand_dims(arr, axis=0)  # (1, 28, 28[, 1])
    return arr, img

if file is not None:
    X, preview = preprocess(file, invert=invert)

    st.subheader("Aperçu (redimensionné 28×28, niveaux de gris)")
    st.image(preview, caption="Image prétraitée", width=200, clamp=True)

    if st.button("Prédire"):
        preds = model.predict(X)
        label = int(np.argmax(preds, axis=1)[0])
        st.markdown(f"### ✅ Chiffre prédit : **{label}**")
        st.write("Distribution des probabilités :", np.round(preds[0], 3))

# Astuce d’exécution :
# 1) enregistre ce fichier comme app.py
# 2) lance : streamlit run app.py
