# Meal Memory

Meal Memory turns food photos into a searchable personal recipe journal.
It suggests dish labels, retrieves related recipes, and saves photos,
confirmed dish names, recipes, and notes for later.

## What it Does

Meal photos can become buried in camera rolls and disconnected from recipes. Meal Memory helps users revisit meals they enjoyed: upload a
photo, review three dish suggestions, confirm or correct
the dish name, and select a related recipe. The photo, recipe, and
personal notes are stored locally and can be searched later. Recognition
uses a fine-tuned EfficientNet-B0 classifier for 20 food categories;
recipe retrieval uses pretrained MiniLM sentence embeddings over
3,592 recipes. Every saved dish label requires user confirmation,
including high-confidence predictions.

## Quick Start

Python 3.11 is recommended. The image classifier was trained and fine-tuned using CUDA GPU acceleration on Duke Open OnDemand. The finished application runs locally on CPU using the saved model, so users do not need a GPU, Duke account, paid API, or model retraining.

```bash
git clone https://github.com/liswoodamanda/meal-memory.git
cd meal-memory
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create the input directory with `mkdir -p data/raw` (macOS/Linux).
Obtain RecipeNLG through its official download process and place the
complete CSV at `data/raw/full_dataset_complete.csv`. Review and accept
the dataset terms before use.

```bash
python data/prepare_recipes.py --csv data/raw/full_dataset_complete.csv
python -m streamlit run app.py
```

Open the local URL printed by Streamlit.

See [SETUP.md](SETUP.md) for data access, Windows commands, troubleshooting,
storage details, and a complete workflow test.

## Video Links

- **Project demo (3–5 minutes):** [Download and watch the demo (MP4, 8.8 MB)](videos/MealMemory_ProjectDemo.mp4)
- **Technical walkthrough (9:44):** [Download and watch (MP4)](videos/MealMemory_TechnicalWalkthrough.mp4)

## Evaluation

Model configuration and checkpoint locations are documented in
[models/README.md](models/README.md).

### Food recognition

The model recognizes 20 selected Food-101 categories. Each category uses
600 training, 75 validation, 75 calibration, and 250 test images.
The official test partition was reserved for final evaluation.

The final model fine-tunes the last two EfficientNet feature blocks,
uses training augmentation, and was selected by validation loss.

| Metric | Held-out test result |
|---|---:|
| Test images | 5,000 |
| Top-one accuracy | 86.5% |
| Top-three accuracy | 97.1% |
| Macro-F1 | 0.8649 |
| Cross-entropy | 0.4369 |

### Confidence-based review

A threshold was chosen using the separate calibration partition to
target 90% accuracy among accepted predictions, then fixed before testing.

| Measure | Supported-category test result |
|---|---:|
| Predictions passing the threshold | 4,371 / 5,000 |
| Coverage | 87.4% |
| Accuracy among accepted predictions | 92.3% |
| Photos flagged for additional review | 629 |

The 92.3% figure applies only to predictions passing the threshold,
not to all test images.

In a separate probe of 1,620 images from 81 unsupported Food-101
categories, 54.9% still passed the threshold. Confidence therefore
does not reliably identify unsupported foods. Examples included
pho predicted as ramen and sashimi predicted as sushi.

All saved labels require user confirmation, and users can enter a
different dish name.

### Training experiments

| Experiment | Selected validation loss | Validation accuracy |
|---|---:|---:|
| Initial frozen backbone | 0.6686 | 80.1% |
| Frozen backbone, five additional epochs | 0.6539 | 80.2% |
| Partial fine-tuning, backbone LR 1e-5 | 0.6386 | 81.6% |
| Partial fine-tuning, backbone LR 3e-5 | 0.6257 | 81.9% |
| Partial fine-tuning with augmentation | 0.6077 | 81.9% |

Additional experiments compared three backbone learning rates and a
two-factor ablation of backbone freezing and label smoothing.
Label smoothing did not improve validation loss in the tested settings.

Experiments use one split and seed; differences should not be interpreted
as proof of general superiority. Detailed results are in
[docs/results](docs/results).

### Recipe retrieval

TF-IDF keyword retrieval, MiniLM semantic retrieval, and hybrid
reciprocal-rank fusion were compared over the same recipe collection.

An exploratory top-one audit covered 10 constructed queries and
21 unique query–recipe pairs across the three methods.

| Method | Full matches | Acceptable matches | Mean relevance |
|---|---:|---:|---:|
| Keyword | 6/10 | 8/10 | 2.4/3 |
| Semantic | 9/10 | 9/10 | 2.8/3 |
| Hybrid | 9/10 | 9/10 | 2.8/3 |

Full matches received relevance grade 3; acceptable matches received
grade 2 or 3. Semantic search was selected as the application default
because hybrid search offered no measured advantage in this audit.

The queries and relevance grades were developed with ChatGPT assistance;
Amanda reviewed and entered the grades. The audit was reduced from a larger
planned evaluation after grading began. It is exploratory, not an independent
human evaluation or user study; see [ATTRIBUTION.md](ATTRIBUTION.md).

### Functional testing and limitations

The application was tested locally on an Apple Silicon Mac using CPU
inference. Photo upload, dish confirmation, recipe retrieval, saving,
searching, and persistence after an application restart were verified.

The app retrieves related recipes rather than reconstructing an exact
recipe from a photograph. Ingredient preferences influence ranking
but are not guaranteed constraints. Source recipes may contain
incomplete instructions or corrupted quantities.

Recognition is limited to 20 categories. Visually similar dishes,
mixed plates, and heavy toppings can produce confident errors.
Non-food detection has not been evaluated.

This is a personal application with one local collection per instance.
It does not provide separate user accounts or public hosting.

![Held-out test confusion matrix for the 20 supported food categories](docs/results/image_test_confusion_matrix.png)

## Individual Contributions

**Amanda Liswood — solo project.** Completed the project individually
with AI development assistance, including model experimentation,
evaluation, data preparation, application integration, testing,
and documentation.

ChatGPT assisted with planning, code generation, debugging,
explanations, and documentation. See [ATTRIBUTION.md](ATTRIBUTION.md)
and the code-level attribution comments for details.
