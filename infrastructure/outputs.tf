output "resource_group_name" {
  value = azurerm_resource_group.weather.name
}

output "storage_account_name" {
  value = azurerm_storage_account.weather.name
}

output "storage_account_primary_endpoint" {
  value = azurerm_storage_account.weather.primary_blob_endpoint
}