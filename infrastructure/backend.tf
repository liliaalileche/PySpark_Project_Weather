terraform {
  backend "azurerm" {
    storage_account_name = "weatherdatavo69rbbr"
    container_name       = "tfstate"
    key                  = "weather.tfstate"
    use_azuread_auth     = true
  }
}