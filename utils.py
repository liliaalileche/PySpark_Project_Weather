
import os
import io
import numpy as np
from PIL import Image, ImageFile
from pathlib import Path
import sys

from pyspark.sql import SparkSession
from pyspark.sql.functions import udf
from pyspark.sql.types import StructType, StructField, IntegerType, BinaryType

from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient




# Configuration de l'environnement
if os.name == "nt":
    # Configuration Windows
    os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-17"
    os.environ["PATH"] = (
        os.environ["JAVA_HOME"] + r"\bin;" + os.environ["PATH"]
    )

    os.environ["PYSPARK_PYTHON"] = (
        r"E:\IABD\PySpark\core-env\Scripts\python.exe"
    )

    os.environ["HADOOP_HOME"] = r"C:\hadoop"
    os.environ["PATH"] = (
        os.environ["HADOOP_HOME"] + r"\bin;" + os.environ["PATH"]
    )

else:
    # Configuration Linux (Docker / Azure)
    # JAVA_HOME sera fourni par l'environnement Linux.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable




IMG_SIZE = 128
PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = str(
    PROJECT_DIR / "models" / "best_weather_cnn.keras"
)

LABEL_MAPPING_PATH = str(
    PROJECT_DIR / "output" / "label_mapping.parquet"
)

# Configuration Azure Blob Storage
AZURE_STORAGE_ACCOUNT = "weatherdatavo69rbbr"
AZURE_CONTAINER = "processed"

AZURE_MODEL_BLOB = "models/best_weather_cnn.keras"
AZURE_MAPPING_PREFIX = "label_mapping/"

AZURE_MODEL_LOCAL = Path(MODEL_PATH)
AZURE_MAPPING_LOCAL = Path(LABEL_MAPPING_PATH)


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
    # Identique à la version utilisée pour construire le dataset d'entraînement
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

def download_artifacts_from_azure():
    """
    Télécharge le modèle CNN et le mapping depuis Azure
    uniquement s'ils ne sont pas déjà disponibles localement.
    """

    model_exists = AZURE_MODEL_LOCAL.exists()

    mapping_exists = (
        AZURE_MAPPING_LOCAL.exists()
        and any(AZURE_MAPPING_LOCAL.glob("part-*.parquet"))
    )

    if model_exists and mapping_exists:
        print("Modèle et mapping déjà présents localement.")
        return

    account_url = (
        f"https://{AZURE_STORAGE_ACCOUNT}.blob.core.windows.net"
    )

    with DefaultAzureCredential() as credential:
        blob_service = BlobServiceClient(
            account_url=account_url,
            credential=credential
        )

        container_client = blob_service.get_container_client(
            AZURE_CONTAINER
        )

        # Télécharger le modèle si nécessaire
        if not model_exists:
            AZURE_MODEL_LOCAL.parent.mkdir(
                parents=True, exist_ok=True
            )

            blob_client = container_client.get_blob_client(
                AZURE_MODEL_BLOB
            )

            with open(AZURE_MODEL_LOCAL, "wb") as file:
                file.write(blob_client.download_blob().readall())

            print("Modèle téléchargé depuis Azure.")

        # Télécharger le mapping si nécessaire
        if not mapping_exists:
            AZURE_MAPPING_LOCAL.mkdir(
                parents=True, exist_ok=True
            )

            blobs = container_client.list_blobs(
                name_starts_with=AZURE_MAPPING_PREFIX
            )

            for blob in blobs:
                if not (
                    blob.name.endswith(".parquet")
                    or blob.name.endswith("_SUCCESS")
                ):
                    continue

                relative_path = blob.name[len(AZURE_MAPPING_PREFIX):]
                destination = AZURE_MAPPING_LOCAL / relative_path

                destination.parent.mkdir(
                    parents=True, exist_ok=True
                )

                blob_client = container_client.get_blob_client(
                    blob.name
                )

                with open(destination, "wb") as file:
                    file.write(blob_client.download_blob().readall())

            print("Mapping téléchargé depuis Azure.")

        blob_service.close()

def load_model_and_mapping():
    # Charge le modèle Keras et le mapping label et index (une seule fois)
    global _model, _index_to_label
    
    download_artifacts_from_azure()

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
        .toLocalIterator()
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

