import streamlit as st
from PIL import Image
import pandas as pd

from predict_pyspark import predict_multiple_images

st.set_page_config(page_title="Classification Meteo", page_icon="🌦️", layout="centered")

st.title("🌦️ Classification d'images meteorologiques")
st.write("Uploade une image et le modele predit la condition meteo.")

# --- Clé dynamique pour pouvoir reset le uploader ---
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

uploaded_files = st.file_uploader(
    "Choisis une image ou plusieurs images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.uploader_key}",  # <-- clé dynamique
)

if uploaded_files:

    col_predict, col_clear = st.columns([1, 1])

    with col_predict:
        launch = st.button("Lancer les prédictions")

    with col_clear:
        if st.button("Vider les images"):
            st.session_state.uploader_key += 1  # change la clé -> reset le widget
            st.rerun()

    if launch:
        images_bytes = [file.getvalue() for file in uploaded_files]

        with st.spinner("Traitement Spark en cours..."):
            results = predict_multiple_images(images_bytes)

        for file, result in zip(uploaded_files, results):
            image = Image.open(file)
            st.divider()
            col1, col2 = st.columns([1, 2])

            with col1:
                st.image(image, caption=file.name, use_container_width=True)

            with col2:
                st.success(
                    f"""
                    Classe : {result['label'].upper()}

                    Confiance :
                    {result['confidence']*100:.2f} %
                    """
                )
                probs_df = pd.DataFrame(
                    {
                        "Classe": list(result["probabilities"].keys()),
                        "Probabilité": list(result["probabilities"].values()),
                    }
                )
                st.bar_chart(probs_df.set_index("Classe"))

else:
    st.info("En attente d'une image...")