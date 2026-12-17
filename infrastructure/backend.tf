terraform {
  backend "azurerm" {
    resource_group_name  = "rg-weather-devops"
    storage_account_name = "weatherdatavo69rbbr"
    container_name       = "tfstate"
    key                  = "weather.tfstate"

    use_azuread_auth = true
  }
}