# Setup

## Requirements

- Python 3.11
- Git
- Internet access for package installation, the RecipeNLG download,
  and the initial pretrained embedding-model download
- Several GB of free disk space for the source recipe CSV and dependencies

The application runs on CPU. A GPU is not required for inference,
recipe retrieval, or meal storage. GPU resources were used for
image-model training.

Local application execution was verified on an Apple Silicon Mac
using Python 3.11.7. Other platforms have not been independently tested.

## 1. Clone the repository

```bash
git clone https://github.com/liswoodamanda/meal-memory.git
cd meal-memory
```

Run subsequent commands from this project directory.

## 2. Create a virtual environment

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The dependency file records the working local environment. Platform-specific
installation issues may require compatible package versions; record any changes.

## 3. Check the included image model

The repository should contain:

```text
checkpoints/efficientnet_augmented_v1/best.pt
docs/results/review_threshold.json
```

The checkpoint supplies the trained 20-class model. No image-model training
or Food-101 download is needed to run the application.

## 4. Obtain RecipeNLG

Download RecipeNLG through its official page:

https://recipenlg.cs.put.poznan.pl/dataset

Review and accept the dataset's terms, including its restriction to
noncommercial research and educational use. The raw recipe corpus is
not included in this repository.

Create the destination directory first (`mkdir -p data/raw` on macOS/Linux;
`New-Item -ItemType Directory -Force data/raw` in PowerShell).
Extract the downloaded CSV if necessary. Place the complete CSV at:

```text
data/raw/full_dataset_complete.csv
```

The filename may be changed when moving it into this location.
For the source version used in this project, the CSV size is
2,294,981,083 bytes.

## 5. Build the recipe index

```bash
python data/prepare_recipes.py --csv data/raw/full_dataset_complete.csv
```

This scans the CSV in chunks, parses and deduplicates candidate recipes,
performs reproducible sampling, applies the committed filtering rules,
and generates normalized MiniLM embeddings on CPU.

Expected final output:

```text
Recipe index ready: 3,592 recipes
Document hash: 18137822a276dfed3a523a78e7a67b6b491c0a04ab6d629fc6fca8aa2401275a
```

The script creates:

```text
data/recipe_index/recipe_documents_v1.jsonl
data/recipe_index/recipe_embeddings_v1.npy
data/recipe_index/index_metadata_v1.json
```

Preparation time depends on the computer and download speed.
This step does not train or modify the image classifier.

## 6. Run Meal Memory

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally:

http://localhost:8501

The app loads pretrained MiniLM on first use. No paid API or API key
is required.

If the port is occupied:

```bash
python -m streamlit run app.py --server.port 8502
```

Stop the app with Ctrl+C.

## 7. Test the complete workflow

1. Upload a JPEG or PNG food photo under 10 MB and 25 megapixels.
2. Review the top three dish suggestions.
3. Confirm a suggestion or enter a corrected dish name.
4. Optionally enter recipe preferences.
5. Select "Confirm dish and find recipes."
6. Inspect and select a related recipe, attach a personal recipe URL,
   or choose to save without a recipe.
7. Add a note and save the meal.
8. Open "My meals" and search by dish, note, or saved recipe title.
9. Stop and restart the app. Confirm that the saved meal remains.

Recipe suggestions are retrieved from RecipeNLG, not generated.
They are related recipes, not recovery of the exact recipe from a photo.

Preferences influence ranking but are not guaranteed dietary constraints.
Dataset recipes may contain incomplete instructions or corrupted quantities.

## Saved data and backup

Personal meals, photos, notes, and attached recipes are stored in:

```text
storage/meals.sqlite3
```

The storage directory is excluded from Git. Saved meals survive application
restarts as long as this directory is retained.

"My meals" provides a database-download button for personal backup.
The application does not currently provide a backup-import interface.

This is a personal prototype with one collection per application instance,
not a multi-user service with separate accounts. Run it locally for
personal use.

## Model limitations

Food recognition supports 20 trained categories. Other foods may still
receive confident, incorrect suggestions. A confidence threshold prompts
additional review but is not a reliable unsupported-food detector.

Every saved dish label requires user confirmation. Users can enter a dish
outside the supported categories, although recipe coverage is limited
by the prepared collection.

## Experiments and evaluation

- `notebooks/01_data_and_baseline.ipynb`: image-data preparation and training experiments
- `notebooks/02_recipe_retrieval.ipynb`: recipe retrieval and exploratory relevance audit
- `notebooks/03_image_evaluation.ipynb`: calibration, held-out evaluation, and failure analysis
- `docs/results/`: saved experiment tables, metrics, and figures
- `ATTRIBUTION.md`: AI assistance, data, model, and library attribution

The application does not require running these notebooks. To open them locally,
install JupyterLab in your activated environment if needed:

```bash
python -m pip install jupyterlab
python -m jupyterlab
```

Each notebook finds the repository from its current directory. Leave its
experiment flag set to `False` to review saved evidence with Run All:

- Notebook 01: `RUN_TRAINING = False` displays split counts, training curves,
  and experiment comparisons without training or requiring checkpoints.
- Notebook 02: `RUN_RECIPE_EXPERIMENTS = False` displays preparation summaries
  and verifies the final retrieval audit from committed judgments. No new
  grading, raw recipe CSV, or embedding-model download is needed.
- Notebook 03: `RUN_IMAGE_EVALUATION = False` reviews saved predictions and
  metrics and regenerates the confusion matrix without model inference.

Review mode does not write to project files. The original saved experiment
outputs and photo grids are retained; image grids can only be regenerated when
Food-101 is installed. Optional experiment cells retain the training and
retrieval methods, with prerequisites explained at the top of each notebook.
Use a separate experimental checkout and unused output paths for training
reproduction. Model evaluation rechecks write to
`docs/results/notebook_recheck/` rather than the application's committed
threshold and test-result files.
