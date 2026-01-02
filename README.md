# Weathering prediction with ResNet-18

This repository contains MATLAB (R2025a) scripts to train and deploy a ResNet-18–based classifier for igneous rock core weathering grades. The pipeline uses transfer learning with minimal code so you can focus on preparing a clean, class-balanced dataset.

![sample core](sample_core.jpg)

> Replace the placeholder image above with your own representative field photo if you embed this README in a report.

## Dataset layout
Organize images by weathering grade so MATLAB can read labels from folder names:

```
data/weathering_images/
  W1_Fresh/
  W2_SlightlyWeathered/
  W3_ModeratelyWeathered/
  W4_HighlyWeathered/
  W5_CompleteWeathering/
```

If you already have train/validation/test splits, set `useHoldoutSplit = false` in the training script and create `train`, `validation`, and `test` subfolders inside `data/weathering_images` following the same class subfolder naming.

## Training (MATLAB R2025a)
Run the training script from MATLAB or the command line:

```matlab
cd /path/to/repo
matlab -batch "run('matlab/train_weathering_resnet18.m')"
```

Key behaviors:
- Uses ResNet-18 from the Deep Learning Toolbox Model support package.
- Applies light augmentations (rotation, scale, translation, reflection) to improve generalization.
- Splits the data into train/validation/test with per-class balance when `useHoldoutSplit` is enabled.
- Saves the trained network and metadata to `weathering_resnet18.mat`.

You can adjust hyperparameters at the top of `matlab/train_weathering_resnet18.m` (batch size, epochs, learning rate, split ratios, and output path).

## Inference
Load the saved model and classify a new image:

```matlab
[label, score] = predict_weathering("weathering_resnet18.mat", ...
    "data/weathering_images/W3_ModeratelyWeathered/example.jpg");
```

The helper function resizes the image to the network input size and returns the predicted label plus its confidence score.

## Tips for higher accuracy
- Capture images under consistent lighting and distance to reduce intra-class variance.
- Keep class balance within ±10% to avoid bias toward abundant grades.
- Increase `maxEpochs` and enable more aggressive augmentation if the model overfits (watch validation loss).
- Consider cropping to core-only regions or masking backgrounds before training.

## Files
- `matlab/train_weathering_resnet18.m` — end-to-end training, evaluation, and model export.
- `matlab/predict_weathering.m` — convenience wrapper for single-image inference.
