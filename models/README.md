# Models

This directory records the trained classifier configuration. The existing
checkpoint location is retained so the tested application does not change.

| Resource | Location and role |
|---|---|
| Model configuration | [model_manifest.json](model_manifest.json): architecture, 20-class mapping, selected epoch, training configuration, and checkpoint checksum |
| Trained weights | [best.pt](../checkpoints/efficientnet_augmented_v1/best.pt): selected epoch-5 EfficientNet-B0 checkpoint |
| Runtime loading | [src/inference.py](../src/inference.py): `FoodRecognizer` builds the 20-output network, loads the checkpoint, and performs prediction |
| Review settings | [review_threshold.json](../docs/results/review_threshold.json): fixed calibration threshold and checkpoint reference |
| Class/split configuration | [food20_config.json](../data/splits/food20_config.json): supported classes and data-partition configuration |

The manifest is descriptive documentation, not an additional runtime input.
The app loads the checkpoint and review settings through `FoodRecognizer`.
It runs on CPU; model retraining is unnecessary. MiniLM is used pretrained
for recipe retrieval and is downloaded through Sentence Transformers.

AI attribution: ChatGPT assisted with documenting the existing model artifacts.
