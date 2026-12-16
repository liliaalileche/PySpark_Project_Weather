import os
from pathlib import Path

from azure.identity import AzureCliCredential
from azure.storage.blob import BlobServiceClient

# Configuration
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "dataset"

CONTAINER_NAME = "raw"
STORAGE_ACCOUNT = os.environ.get("AZURE_STORAGE_ACCOUNT")

if not STORAGE_ACCOUNT:
    raise ValueError("La variable AZURE_STORAGE_ACCOUNT est absente.")

if not DATASET_DIR.exists():
    raise FileNotFoundError(f"Dataset introuvable : {DATASET_DIR}")

# Connexion Azure
credential = AzureCliCredential()

account_url = f"https://{STORAGE_ACCOUNT}.blob.core.windows.net"

blob_service = BlobServiceClient(
    account_url=account_url,
    credential=credential
)

container_client = blob_service.get_container_client(CONTAINER_NAME)

# Upload des images
extensions = {".jpg", ".jpeg", ".png"}
uploaded = 0

for image_path in DATASET_DIR.rglob("*"):
    if image_path.is_file() and image_path.suffix.lower() in extensions:
        blob_name = image_path.relative_to(DATASET_DIR).as_posix()

        with image_path.open("rb") as image_file:
            container_client.upload_blob(
                name=blob_name,
                data=image_file,
                overwrite=True
            )

        uploaded += 1
        print(f"Upload : {blob_name}")

print(f"\nUpload terminé : {uploaded} images.")