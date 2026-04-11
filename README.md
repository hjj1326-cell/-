# Weathering prediction with ResNet

This repository now includes a MATLAB R2025 stability patch for ResNet-based weathering classification training:

- `matlab/resnet50_r2025_stability_patch.m`

Included fixes:
1. Head learning rate lowered to `1e-4`
2. Gradient clipping with L2 norm threshold `1.0`
3. Focal loss clamp adjusted to `pt >= 1e-4`
