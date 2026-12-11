# Skin Disease Detection

Author: Kunal Deo

## Problem Definition

Develop an API and mobile solution to detect skin diseases without requiring physical interaction with a dermatologist, with results shareable between patient and doctor.

## Project Details

This application classifies skin conditions into four categories: `healthy`, `lupus`, `ringworm`, and `scalp_infections`.

### Dataset & Training Pipeline

1. **Data Collection**: Combined and segregated images from the following public datasets:
   - https://ieee-dataport.org/documents/image-dataset-various-skin-conditions-and-rashes
   - https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T
2. **Dataset Balancing**: Augmented and trimmed class folders to 800 images per disease (`MamData800/`) to balance the training dataset.
3. **Model Training & Export**: Trained a TensorFlow Lite image classification model and exported `model.tflite` and `labels.txt` for Android integration.

### Python Scripts

- `data_removal.py`: Randomly removes excess images from a folder down to a `--target-count` (supports `--dry-run`, `--seed`, and `--all-files`).
- `data_augmentation.py`: Generates augmented images (random rotation, Gaussian noise, horizontal flip) up to a `--target-count` (supports `--output-dir` and `--seed`).
- `image_classification_code.py`: Trains the TensorFlow Lite image classifier and exports `model.tflite`, `labels.txt`, and optionally `model_quant.tflite`.

### Model & Android Integration

- **Models Evaluated**:
  - `efficientnet-lite0` (used in the project)
  - `efficientnet-lite1`
  - `efficientnet-lite2`
  - `efficientnet-lite3`
  - `efficientnet-lite4`
- **Framework**: TensorFlow Lite
- **Android App (`working/`)**: Built with Android Studio in Java (`model.tflite` in `working/app/src/main/assets/`):
  - `CameraActivity.java`
  - `CameraConnectionFragment.java`
  - `ClassifierActivity.java`
  - `LegacyCameraConnectionFragment.java`
