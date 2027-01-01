# Satellite land classification

A binary CNN baseline for classifying agricultural and non-agricultural image patches. It trains locally, evaluates a held-out split, and predicts a single image.

## Data
Supply images in `DATA/class_0_non_agri/` and `DATA/class_1_agri/`, at least 10 per class. Images and trained weights are not included.

## Setup and usage
Use Python 3.11 with TensorFlow 2.17, NumPy and Pillow installed.

`python land.py train --data DATA --epochs 5 --seed 42 --model model.keras`

`python land.py predict --model model.keras --image path/to/image.jpg`

## Evaluation
The seeded per-class filename split is 70% train, 15% validation, 15% test. RGB images are resized to 64x64. Test accuracy and a two-row confusion matrix are printed.

One local smoke run with 6,000 supplied images, seed 42 and one epoch yielded 98.56% test accuracy; rows actual 0/1, columns predicted 0/1: [[441, 9], [4, 446]].

## Limitations
Image-level splitting can leak near-duplicates or neighboring locations across splits. Use geographically disjoint data and independent validation before deployment.
This is a small CNN, not a pretrained CNN-ViT comparison. Scores depend on the supplied dataset; the class-1 score is not calibrated.

## Install and test

`python -m pip install -r requirements.txt`

`python -m unittest -v`
