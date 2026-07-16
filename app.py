from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from tensorflow.keras import models


# ============================================================
# 1. Configuration générale de l'application
# ============================================================

st.set_page_config(
    page_title="Classification météo par CNN",
    page_icon="🌦️",
    layout="wide"
)


# ============================================================
# 2. Chemins vers les fichiers du projet
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "best_weather_cnn.keras"
)

CLASS_NAMES_PATH = (
    BASE_DIR
    / "delivery"
    / "config"
    / "class_names.json"
)

METADATA_PATH = (
    BASE_DIR
    / "delivery"
    / "config"
    / "model_metadata.json"
)


# ============================================================
# 3. Chargement du modèle et des fichiers JSON
# ============================================================

@st.cache_resource
def load_cnn_model():
    """
    Charge le CNN une seule fois et le conserve en mémoire.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}"
        )

    return keras.models.load_model(MODEL_PATH)


def load_json_file(file_path: Path):
    """
    Charge un fichier JSON.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"Fichier JSON introuvable : {file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


try:
    model = load_cnn_model()

    class_names = load_json_file(
        CLASS_NAMES_PATH
    )

    metadata = load_json_file(
        METADATA_PATH
    )

except Exception as error:
    st.error(
        "Impossible de charger les fichiers nécessaires."
    )

    st.exception(error)
    st.stop()


# ============================================================
# 4. Vérification des catégories
# ============================================================

if not isinstance(class_names, list):
    st.error(
        "class_names.json doit contenir une liste ordonnée "
        "des catégories."
    )
    st.stop()

number_of_classes = len(class_names)

model_output_classes = int(
    model.output_shape[-1]
)

if number_of_classes != model_output_classes:
    st.error(
        "Le nombre de catégories dans class_names.json "
        "ne correspond pas à la sortie du modèle."
    )

    st.write(
        "Nombre de catégories dans le JSON :",
        number_of_classes
    )

    st.write(
        "Nombre de sorties du CNN :",
        model_output_classes
    )

    st.stop()


# ============================================================
# 5. Récupération de la taille attendue par le CNN
# ============================================================

model_image_height = int(
    model.input_shape[1]
)

model_image_width = int(
    model.input_shape[2]
)

model_channels = int(
    model.input_shape[3]
)


# ============================================================
# 6. Prétraitement des images
# ============================================================

def prepare_image(image: Image.Image) -> np.ndarray:
    """
    Applique le même type de prétraitement que celui utilisé
    pour préparer les images du CNN :

    - conversion en RGB ;
    - redimensionnement ;
    - conversion en float32 ;
    - normalisation entre 0 et 1 ;
    - ajout de la dimension du batch.
    """

    image = image.convert("RGB")

    image = image.resize(
        (
            model_image_width,
            model_image_height
        )
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ============================================================
# 7. Fonction de prédiction
# ============================================================

def predict_weather(image: Image.Image) -> dict:
    """
    Retourne la catégorie principale, la confiance
    et les trois catégories les plus probables.
    """

    image_array = prepare_image(image)

    probabilities = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    confidence = float(
        probabilities[predicted_index]
    )

    top_indices = np.argsort(
        probabilities
    )[-3:][::-1]

    top_predictions = []

    for index in top_indices:
        index = int(index)

        top_predictions.append(
            {
                "Catégorie": class_names[index],
                "Confiance": float(
                    probabilities[index]
                )
            }
        )

    return {
        "predicted_index": predicted_index,
        "predicted_label": class_names[predicted_index],
        "confidence": confidence,
        "top_3": top_predictions
    }


# ============================================================
# 8. En-tête de l'application
# ============================================================

st.title("🌦️ Classification d’images météorologiques")

st.write(
    """
    Cette application utilise un réseau de neurones
    convolutif, ou CNN, pour déterminer la catégorie
    météorologique représentée sur une image.
    """
)


# ============================================================
# 9. Informations principales sur le modèle
# ============================================================

st.subheader("Informations sur le modèle")

column_1, column_2, column_3, column_4 = st.columns(4)

with column_1:
    st.metric(
        "Type de modèle",
        "CNN"
    )

with column_2:
    st.metric(
        "Taille d’entrée",
        f"{model_image_width} × {model_image_height}"
    )

with column_3:
    st.metric(
        "Nombre de classes",
        number_of_classes
    )

with column_4:
    test_accuracy = metadata.get(
        "test_accuracy"
    )

    if test_accuracy is not None:
        st.metric(
            "Accuracy test",
            f"{float(test_accuracy) * 100:.2f} %"
        )
    else:
        st.metric(
            "Accuracy test",
            "Non renseignée"
        )


# ============================================================
# 10. Import d'une ou plusieurs images
# ============================================================

st.divider()

st.subheader("Tester le modèle")

uploaded_files = st.file_uploader(
    "Chargez une ou plusieurs images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    help=(
        "Vous pouvez sélectionner plusieurs images "
        "de validation en même temps."
    )
)

if not uploaded_files:
    st.info(
        "Chargez au moins une image pour lancer "
        "une prédiction."
    )


# ============================================================
# 11. Prédictions
# ============================================================

for uploaded_file in uploaded_files:

    try:
        image = Image.open(uploaded_file)

        prediction = predict_weather(image)

        st.divider()

        image_column, result_column = st.columns(
            [1, 2]
        )

        with image_column:
            st.image(
                image,
                caption=uploaded_file.name,
                use_container_width=True
            )

        with result_column:
            st.subheader(
                prediction["predicted_label"]
            )

            st.metric(
                "Confiance de la prédiction",
                f"{prediction['confidence'] * 100:.2f} %"
            )

            st.write("### Trois catégories principales")

            top_3_dataframe = pd.DataFrame(
                prediction["top_3"]
            )

            top_3_dataframe["Confiance"] = (
                top_3_dataframe["Confiance"] * 100
            )

            top_3_dataframe["Confiance"] = (
                top_3_dataframe["Confiance"]
                .map(lambda value: f"{value:.2f} %")
            )

            st.dataframe(
                top_3_dataframe,
                hide_index=True,
                use_container_width=True
            )

    except UnidentifiedImageError:
        st.error(
            f"Le fichier {uploaded_file.name} "
            "n’est pas une image valide."
        )

    except Exception as error:
        st.error(
            f"Erreur pendant l’analyse de "
            f"{uploaded_file.name}."
        )

        st.exception(error)