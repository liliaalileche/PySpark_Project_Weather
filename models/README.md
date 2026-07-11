# Modèle final de classification météo

## Modèle retenu

`best_weather_mobilenet_continued.keras`

## Architecture

MobileNetV2 avec transfert d'apprentissage.

## Entrée attendue

- image convertie en RGB ;
- image redimensionnée en 224 × 224 ;
- tableau de type `float32` ;
- pixels divisés par 255 ;
- ajout d'une dimension batch.

La normalisation MobileNetV2 de `[0, 1]` vers `[-1, 1]`
est déjà intégrée dans le modèle.

Il ne faut donc pas appliquer en plus :

`mobilenet_v2.preprocess_input`

## Fichiers associés

- `delivery/config/class_names.json`
- `delivery/config/model_metadata.json`

## Résultats

- accuracy de validation : environ 82,45 %
- accuracy de test : environ 77,7 %

## Modèle précédent

Le CNN simple avait obtenu environ 53,31 % d'accuracy
sur le jeu de validation.
