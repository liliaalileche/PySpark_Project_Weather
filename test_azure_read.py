from azure.identity import AzureCliCredential
from azure.storage.blob import BlobServiceClient

ACCOUNT_NAME = "weatherdatavo69rbbr"
CONTAINER_NAME = "raw"

credential = AzureCliCredential()

account_url = f"https://{ACCOUNT_NAME}.blob.core.windows.net"

blob_service_client = BlobServiceClient(
    account_url=account_url,
    credential=credential
)

container_client = blob_service_client.get_container_client(
    CONTAINER_NAME
)

# Récupérer une image depuis Azure
blobs = container_client.list_blobs()
first_blob = next(blobs, None)

if first_blob is None:
    print("Le conteneur raw est vide.")
else:
    print("Image trouvée :", first_blob.name)

    blob_client = container_client.get_blob_client(first_blob.name)

    image_bytes = blob_client.download_blob().readall()

    print("Téléchargement réussi !")
    print("Taille de l'image :", len(image_bytes), "octets")