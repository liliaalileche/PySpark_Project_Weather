from azure.identity import AzureCliCredential
from azure.storage.blob import BlobServiceClient

ACCOUNT_NAME = "weatherdatavo69rbbr"

credential = AzureCliCredential()

account_url = f"https://{ACCOUNT_NAME}.blob.core.windows.net"

blob_service_client = BlobServiceClient(
    account_url=account_url,
    credential=credential
)

print("Connexion Azure Blob Storage réussie !")

containers = blob_service_client.list_containers()

print("\nConteneurs disponibles :")

for container in containers:
    print("-", container["name"])