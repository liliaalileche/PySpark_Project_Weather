# PySpark Weather – Classification d'images météorologiques

<!-- BADGES -->

Application qui reconnaît un phénomène météo à partir d'une photo. Les images sont préparées avec **PySpark**, classées par un **réseau de neurones convolutif (CNN)** TensorFlow/Keras et présentées dans une interface **Streamlit**. Les données sont stockées dans **Azure Blob Storage**, l'infrastructure est décrite avec **Terraform** et déployée par **Azure DevOps**.

## Sommaire

- [Architecture](#architecture)
- [Données](#données)
- [Modèle](#modèle)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Infrastructure Terraform](#infrastructure-terraform)
- [CI/CD](#cicd)
- [Structure du projet](#structure-du-projet)
- [Limites et améliorations](#limites-et-améliorations)
- [Auteurs](#auteurs)

## Architecture

```mermaid
flowchart LR
    subgraph App["Application"]
        U[Utilisateur] --> S[Streamlit<br/>app.py]
        S --> P[PySpark<br/>prétraitement]
        P --> C[CNN Keras<br/>prédiction]
        C --> S
    end

    subgraph Azure["Azure Blob Storage"]
        RAW[(raw<br/>dataset)]
        PROC[(processed<br/>modèle et mapping)]
        RES[(results)]
    end

    PROC -->|si absents en local| C

    subgraph DevOps["GitHub et Azure DevOps"]
        G[GitHub] --> CI[Pipelines CI]
        G --> CD[Pipeline CD]
    end

    CD -->|Terraform| Azure
```

Déroulement d'une prédiction :

1. L'utilisateur dépose une ou plusieurs images dans Streamlit.
2. PySpark convertit chaque image en RGB, la redimensionne en 128 × 128 et normalise ses pixels entre 0 et 1.
3. Le CNN traite toutes les images en un seul lot.
4. L'application affiche, pour chaque image, la classe prédite, le niveau de confiance et la probabilité de chaque classe.

## Données

Le dataset contient **6 862 images** réparties en 11 classes.

| Classe | Signification | Images |
|---|---|---:|
| `rime` | Givre blanc | 1 160 |
| `fogsmog` | Brouillard ou smog | 851 |
| `dew` | Rosée | 698 |
| `sandstorm` | Tempête de sable | 692 |
| `glaze` | Verglas | 639 |
| `snow` | Neige | 621 |
| `hail` | Grêle | 591 |
| `rain` | Pluie | 526 |
| `frost` | Gelée | 475 |
| `lightning` | Éclair | 377 |
| `rainbow` | Arc-en-ciel | 232 |

Les classes étant déséquilibrées, chacune est ramenée à 232 images, soit la taille de la plus petite. Les 2 552 images conservées sont ensuite séparées ainsi :

| Jeu | Images |
|---|---:|
| Entraînement | 1 778 |
| Validation | 392 |
| Test | 382 |

La préparation se trouve dans `main.ipynb`.

## Modèle

Le CNN est entraîné dans `Entrainement_CNN_Weather.ipynb` (Google Colab, GPU).

| Élément | Choix |
|---|---|
| Entrée | 128 × 128 × 3 |
| Augmentation | Miroir horizontal, zoom de 10 % |
| Convolutions | 3 blocs de 32, 64 et 128 filtres, avec max pooling |
| Classification | Global average pooling, dense 64, dropout 0,30, softmax 11 |
| Paramètres | 102 219 |
| Optimiseur | Adam, taux d'apprentissage initial de 0,001 |
| Entraînement | 50 époques maximum, lots de 32, arrêt anticipé |

Le modèle conservé est celui de l'époque 30, qui a la plus faible perte de validation : **1,125**, pour une accuracy de validation de **58,7 %**. À titre de comparaison, un choix au hasard entre 11 classes donnerait environ 9 %.

## Installation

### Prérequis

- Python 3.11
- Java 17 (nécessaire à Spark)
- Sous Windows : Hadoop (`winutils.exe`) dans `C:\hadoop`
- Azure CLI et Terraform 1.5 ou plus, seulement pour la partie Azure

### Étapes

```bash
git clone https://github.com/liliaalileche/PySpark_Project_Weather.git
cd PySpark_Project_Weather
python -m venv .venv
```

Activer l'environnement :

```powershell
# Windows
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux
source .venv/bin/activate
```

Installer les dépendances :

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Windows :** les chemins de Java, Hadoop et Python sont écrits au début de `utils.py`. Adaptez `JAVA_HOME`, `HADOOP_HOME` et `PYSPARK_PYTHON` à votre machine.
>
> **Linux :** `utils.py` utilise l'interpréteur Python actif. Java 17 doit être installé.

## Utilisation

### Lancer l'application

```bash
streamlit run app.py
```

L'application s'ouvre sur <http://localhost:8501>. Le dossier `test_images/` contient des images à essayer.

Le modèle et le mapping des labels sont présents dans le dépôt. S'ils sont absents en local, `utils.py` les télécharge depuis le conteneur `processed`. Il faut alors être connecté avec `az login` et avoir au moins le rôle **Storage Blob Data Reader**.

### Scripts Azure

| Commande | Rôle |
|---|---|
| `python test_azure_connection.py` | Vérifie la connexion et liste les conteneurs |
| `python test_azure_read.py` | Télécharge une image du conteneur `raw` |
| `python scripts/upload_to_azure.py` | Envoie le dataset dans le conteneur `raw` |

Le script d'envoi demande le nom du compte de stockage dans la variable `AZURE_STORAGE_ACCOUNT`, et le rôle **Storage Blob Data Contributor**.

## Infrastructure Terraform

Le dossier `infrastructure/` crée, pour chaque environnement, un groupe de ressources, un Storage Account et trois conteneurs privés.

| | DEV | PROD |
|---|---|---|
| Workspace | `dev` | `prod` |
| Variables | `dev.tfvars` | `prod.tfvars` |
| Groupe de ressources | `rg-weather-devops` | `rg-weather-devops-prod` |
| Région | France Central | France Central |

| Conteneur | Contenu prévu |
|---|---|
| `raw` | Images d'origine |
| `processed` | Modèle et mapping des labels |
| `results` | Résultats des prédictions |

L'état Terraform est stocké à distance dans le conteneur `tfstate`, avec un état séparé par workspace et une authentification Microsoft Entra ID.

Voir les changements prévus sur DEV, sans rien modifier (PowerShell) :

```powershell
az login
cd infrastructure
$env:TF_VAR_subscription_id = az account show --query id -o tsv
terraform init
terraform workspace select dev
terraform plan "-var-file=dev.tfvars"
```

Les déploiements passent par le pipeline CD, pas par un `terraform apply` local.

> **Attention :** le conteneur `tfstate` se trouve dans le Storage Account de DEV. Un `terraform destroy` sur `dev` supprimerait aussi les états de DEV et de PROD.

## CI/CD

| Pipeline | Fichier | Déclenchement | Rôle |
|---|---|---|---|
| CI Python | `azure-pipelines.yml` | `main`, `feature/*`, pull requests | Dépendances, imports et syntaxe |
| CI Terraform | `azure-pipelines-terraform.yml` | Changements Terraform, pull requests | Format, validation, sécurité et plans |
| CD Terraform | `azure-pipelines-terraform-cd.yml` | Changements Terraform sur `main` | Déploiement DEV puis PROD |

```mermaid
flowchart LR
    PR[Pull request] --> V[fmt et validate] --> K[Checkov] --> PL[Plan DEV et PROD] --> AR[Artefacts]
    AR -.-> M[Fusion dans main]
    M --> P2[Validation et plans] --> D[Déploiement DEV] --> A{Approbation<br/>manuelle} --> R[Déploiement PROD]
```

Sécurité du déploiement :

- **Aucun secret dans le dépôt :** Azure DevOps se connecte à Azure par fédération d'identité (OIDC).
- **Approbation manuelle** avant chaque déploiement sur PROD.
- **Arrêt automatique** si un plan prévoit de supprimer une ressource, ou si DEV ne retrouve pas son infrastructure existante.
- **Checkov** signale les points de sécurité à améliorer, sans bloquer le pipeline.

## Structure du projet

```text
.
├── app.py                              # Interface Streamlit
├── utils.py                            # Spark, prétraitement et prédiction
├── main.ipynb                          # Préparation des données
├── Entrainement_CNN_Weather.ipynb      # Entraînement du CNN
├── requirements.txt                    # Dépendances Python
├── dataset/                            # Images, une classe par dossier
├── test_images/                        # Images pour essayer l'application
├── models/best_weather_cnn.keras       # Modèle entraîné
├── output/                             # Données Parquet et mapping des labels
├── scripts/upload_to_azure.py          # Envoi du dataset vers Azure
├── test_azure_connection.py            # Vérification de la connexion
├── test_azure_read.py                  # Vérification de la lecture
├── infrastructure/                     # Code Terraform
├── azure-pipelines.yml                 # CI Python
├── azure-pipelines-terraform.yml       # CI Terraform
└── azure-pipelines-terraform-cd.yml    # CD Terraform
```

## Limites et améliorations

- Enregistrer les prédictions dans le conteneur `results`.
- Ajouter des tests automatisés pour PySpark et le modèle.
- Mesurer les performances sur le jeu de test, en plus de la validation.
- Améliorer l'accuracy, par exemple par transfer learning.
- Déployer l'application Streamlit sur Azure.
- Placer l'état Terraform dans un Storage Account dédié.


