"""
Module de prédiction PySpark pour l'interface Streamlit.

Reprend EXACTEMENT le pipeline de prétraitement utilisé dans main.ipynb
(preprocess_image_udf, IMG_SIZE, etc.) afin de garantir la cohérence
entre l'entraînement et l'inférence.
"""

import os
import io
import numpy as np
from PIL import Image, ImageFile

from pyspark.sql import SparkSession
from pyspark.sql.functions import udf
from pyspark.sql.types import StructType, StructField, IntegerType, BinaryType

# -----------------------------------------------------------------------
# Configuration environnement (identique à la cellule d'init du notebook)
# -----------------------------------------------------------------------
os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-17"
os.environ["PATH"] = os.environ["JAVA_HOME"] + r"\bin;" + os.environ["PATH"]
os.environ["PYSPARK_PYTHON"] = r"E:\IABD\PySpark\core-env\Scripts\python.exe"
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = os.environ["HADOOP_HOME"] + r"\bin;" + os.environ["PATH"]

# -----------------------------------------------------------------------
# Constantes du projet -> A GARDER SYNCHRONISEES avec main.ipynb
# -----------------------------------------------------------------------
IMG_SIZE = 128
MODEL_PATH = "E:/IABD/PySpark/projet/best_weather_cnn.keras"
LABEL_MAPPING_PATH = "file:/e:/IABD/PySpark/projet/output/label_mapping.parquet"

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Caches module-level : persistent tant que le process Streamlit tourne,
# évite de recréer Spark / recharger le modèle à chaque interaction.
_spark = None
_model = None
_index_to_label = None


def get_spark_session():
    global _spark
    if _spark is None:
        _spark = (
            SparkSession.builder
            .appName("WeatherImageClassification-Inference")
            .master("local[2]")
            .config("spark.driver.memory", "3g")
            .getOrCreate()
        )
        _spark.sparkContext.setLogLevel("ERROR")
    return _spark


@udf(BinaryType())
def preprocess_image_udf(content):
    """Identique à la version utilisée pour construire le dataset d'entraînement."""
    try:
        if content is None:
            return None

        img = Image.open(io.BytesIO(content))
        img.draft("RGB", (IMG_SIZE * 2, IMG_SIZE * 2))
        img.load()
        img = img.convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE))
        arr = np.array(img, dtype=np.float32) / 255.0
        result = arr.tobytes()

        del img, arr
        return result

    except Exception:
        return None


def load_model_and_mapping():
    """Charge le modèle Keras et le mapping label<->index (une seule fois)."""
    global _model, _index_to_label

    if _model is None:
        from tensorflow import keras
        _model = keras.models.load_model(MODEL_PATH)

    if _index_to_label is None:
        spark = get_spark_session()
        mapping_pd = spark.read.parquet(LABEL_MAPPING_PATH).toPandas()
        _index_to_label = dict(
            zip(mapping_pd["label_index"].astype(int), mapping_pd["label"])
        )

    return _model, _index_to_label



def predict_multiple_images(images_bytes: list[bytes]) -> list[dict]:
    """
    Prend une liste de bytes d'images,
    applique le preprocessing Spark,
    fait une prédiction batch avec le CNN.

    Retourne une liste :
    [
        {
          "label": "rain",
          "confidence": 0.95,
          "probabilities": {...}
        },
        ...
    ]
    """

    spark = get_spark_session()
    model, index_to_label = load_model_and_mapping()


    # Création DataFrame Spark avec toutes les images
    schema = StructType([
        StructField("image_id", IntegerType(), False),
        StructField("content", BinaryType(), True),
    ])

    df = spark.createDataFrame(
        [(i, img) for i, img in enumerate(images_bytes)],
        schema=schema
)
    


    # Prétraitement Spark
    df = df.withColumn(
        "image_array",
        preprocess_image_udf("content")
    )


    rows = (
        df
        .select(
            "image_id",
            "image_array"
        )
        .collect()
    )


    batch = []
    valid_ids = []


    for row in rows:

        if row["image_array"] is not None:

            arr = np.frombuffer(
                row["image_array"],
                dtype=np.float32
            )

            arr = arr.reshape(
                IMG_SIZE,
                IMG_SIZE,
                3
            )

            batch.append(arr)
            valid_ids.append(row["image_id"])


    if len(batch) == 0:
        raise ValueError(
            "Aucune image valide."
        )


    # Transformation en batch CNN
    batch = np.stack(batch)


    # Une seule prédiction pour toutes les images
    probabilities = model.predict(
        batch,
        verbose=0
    )


    results = []


    for i, probs in zip(valid_ids, probabilities):

        pred_index = int(
            np.argmax(probs)
        )


        results.append(
            {
                "image_id": i,

                "label": index_to_label[pred_index],

                "confidence": float(
                    probs[pred_index]
                ),

                "probabilities": {
                    index_to_label[j]:
                    float(probs[j])
                    for j in range(len(probs))
                }
            }
        )


    return results