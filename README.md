# martIA

Terrain segmentation and route planning for Mars rovers.

Pick a real photo taken by a rover, let a neural network label the terrain (soil, bedrock, sand, big rock), click a destination, and get a route that avoids the dangerous ground.

> **Status:** just started. No model has been trained yet.

## Plan

1. Explore the data and build a clean split, keeping photos of the same place together to avoid leakage.
2. Train a small U-Net from scratch, then one with a pretrained encoder.
3. Build a minimal web demo: photo, terrain mask and route.
4. If time allows: SegFormer, testing on a different rover, uncertainty and model compression.

The route is an illustration drawn on the image, not real rover navigation.

## Structure

| Folder | Contents |
|---|---|
| `notebooks/` | Exploration and training notebooks (Google Colab) |
| `src/martia/` | Reusable code: data, models, metrics, export |
| `web/` | The interactive demo |

## Data

[AI4Mars](https://zenodo.org/records/15995036): rover images with terrain labels collected through crowdsourcing, plus a test set labelled by experts. The dataset is not included in this repository.

Swan et al. (2021), *AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars*, CVPR Workshops.
