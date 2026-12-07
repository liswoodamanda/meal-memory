"""Rebuild Meal Memory's recipe collection and semantic index.

AI attribution: Drafted with assistance from OpenAI ChatGPT.
"""

import argparse
import ast
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd


PATTERNS = {
    "apple_pie": r"\bapple\s+pie\b",
    "caesar_salad": r"\bcaesar\b",
    "cheesecake": r"\bcheesecake\b",
    "chocolate_cake": r"\bchocolate\b.*\bcake\b",
    "french_toast": r"\bfrench\s+toast\b",
    "fried_rice": r"\bfried\s+rice\b",
    "grilled_cheese_sandwich": r"\bgrilled\s+cheese\b",
    "hamburger": r"\b(?:hamburgers?|burgers?)\b",
    "lasagna": r"\blasagn[ae]\b",
    "macaroni_and_cheese": r"\b(?:macaroni|mac)\s+(?:and|n)\s+cheese\b",
    "omelette": r"\bomele(?:t|tte)s?\b",
    "pancakes": r"\bpancakes?\b",
    "pizza": r"\bpizzas?\b",
    "ramen": r"\bramen\b",
    "risotto": r"\brisotto\b",
    "spaghetti_bolognese": r"\bbolognese\b",
    "spaghetti_carbonara": r"\bcarbonara\b",
    "sushi": r"\bsushi\b",
    "tacos": r"\btacos?\b",
    "waffles": r"\bwaffles?\b",
}

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def clean_text(value):
    return " ".join(
        unicodedata.normalize("NFKC", str(value)).split()
    )


def parse_list(value):
    if not isinstance(value, str):
        return []
    try:
        parsed = json.loads(value)
    except (ValueError, TypeError):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError, TypeError, RecursionError):
            return []

    if not isinstance(parsed, list):
        return []
    if not all(isinstance(item, str) for item in parsed):
        return []

    return [clean_text(item) for item in parsed if item.strip()]


def document_hash(documents):
    text = json.dumps(
        documents[["recipe_id", "search_text"]].to_dict("records"),
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_collection(csv_path, classes, rules):
    """Reproduce the notebook's sampling and title filtering."""
    rng = random.Random(386)
    buckets = {name: [] for name in classes}
    counts = {name: 0 for name in classes}
    seen = set()

    compiled = {
        name: re.compile(pattern, re.IGNORECASE)
        for name, pattern in PATTERNS.items()
    }
    combined = "|".join(
        f"(?:{pattern})" for pattern in PATTERNS.values()
    )

    columns = [
        "Unnamed: 0", "title", "ingredients",
        "directions", "link", "source",
    ]
    scanned = 0

    for chunk in pd.read_csv(
        csv_path,
        usecols=columns,
        dtype=str,
        keep_default_na=False,
        chunksize=50_000,
    ):
        scanned += len(chunk)
        titles = (
            chunk["title"].str.lower()
            .str.replace(r"[^a-z0-9]+", " ", regex=True)
            .str.strip()
        )

        candidates = chunk.loc[
            titles.str.contains(combined, regex=True, na=False)
        ]

        for _, row in candidates.iterrows():
            title = clean_text(row["title"])
            normalized = re.sub(
                r"[^a-z0-9]+", " ", title.lower()
            ).strip()

            ingredients = parse_list(row["ingredients"])
            directions = parse_list(row["directions"])

            if not title or len(ingredients) < 2 or not directions:
                continue

            canonical = json.dumps(
                [
                    normalized,
                    sorted(item.casefold() for item in ingredients),
                ],
                ensure_ascii=False,
            )
            fingerprint = hashlib.sha256(
                canonical.encode("utf-8")
            ).hexdigest()

            if fingerprint in seen:
                continue
            seen.add(fingerprint)

            matches = [
                name for name, pattern in compiled.items()
                if pattern.search(normalized)
            ]

            record = {
                "recipe_id": fingerprint,
                "source_record_id": row["Unnamed: 0"],
                "title": title,
                "ingredients": ingredients,
                "directions": directions,
                "source_link_raw": clean_text(row["link"]),
                "source": row["source"],
                "candidate_classes": matches,
            }

            for name in matches:
                counts[name] += 1
                bucket = buckets[name]
                if len(bucket) < 200:
                    bucket.append(record)
                else:
                    replacement = rng.randrange(counts[name])
                    if replacement < 200:
                        bucket[replacement] = record

        if scanned % 500_000 == 0:
            print(f"Scanned {scanned:,} rows", flush=True)

    unique = {
        record["recipe_id"]: record
        for bucket in buckets.values()
        for record in bucket
    }

    filtered = []
    for record in sorted(
        unique.values(), key=lambda item: item["recipe_id"]
    ):
        title = re.sub(
            r"[^a-z0-9]+", " ", record["title"].casefold()
        ).strip()

        retained = []
        for name in record["candidate_classes"]:
            exclusion = rules["title_exclusions"].get(name)
            if exclusion and re.search(exclusion, title):
                continue
            if (
                name == "caesar_salad"
                and rules.get("caesar_requires_word_salad", True)
                and not re.search(r"\bsalad\b", title)
            ):
                continue
            retained.append(name)

        if retained:
            filtered.append({
                **record,
                "candidate_classes": retained,
            })

    print(f"Parsed {scanned:,} source rows")
    return filtered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv", required=True, type=Path,
        help="Officially downloaded RecipeNLG CSV",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]

    with (root / "data/splits/food20_config.json").open() as file:
        classes = json.load(file)["classes"]

    with (
        root / "docs/results/recipe_filter_v2_rules.json"
    ).open() as file:
        rules = json.load(file)

    if set(classes) != set(PATTERNS):
        raise ValueError("Food categories differ from preparation rules.")

    if not args.csv.is_file():
        parser.error(f"Recipe CSV not found: {args.csv}. See SETUP.md step 4.")

    if args.csv.stat().st_size != 2_294_981_083:
        raise ValueError(
            "CSV size differs from the source used for this project. "
            "Check that the download is complete."
        )

    records = build_collection(args.csv, classes, rules)
    if len(records) != 3592:
        raise ValueError(
            f"Expected 3,592 recipes; obtained {len(records):,}. "
            "Existing index was not replaced."
        )

    documents = pd.DataFrame(records)
    documents["search_text"] = [
        f"Recipe: {record['title']}. "
        f"Ingredients: {'; '.join(record['ingredients'])}"
        for record in records
    ]
    fingerprint = document_hash(documents)

    index_dir = root / "data/recipe_index"
    metadata_path = index_dir / "index_metadata_v1.json"

    # Protect an existing index against accidental corpus changes.
    if metadata_path.exists():
        with metadata_path.open() as file:
            previous = json.load(file)
        if previous["ordered_documents_sha256"] != fingerprint:
            raise ValueError(
                "Rebuilt documents differ from the existing index. "
                "No index files were replaced."
            )

    import sentence_transformers
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    embeddings = model.encode(
        documents["search_text"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    assert embeddings.shape == (3592, 384)
    assert np.isfinite(embeddings).all()

    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "recipe_embeddings_v1.npy", embeddings)
    documents.to_json(
        index_dir / "recipe_documents_v1.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
    )

    with metadata_path.open("w") as file:
        json.dump({
            "embedding_model": MODEL_NAME,
            "normalized_embeddings": True,
            "recipe_count": len(documents),
            "embedding_dimension": int(embeddings.shape[1]),
            "max_sequence_length": model.max_seq_length,
            "ordered_documents_sha256": fingerprint,
            "sentence_transformers_version":
                sentence_transformers.__version__,
        }, file, indent=2)

    print(f"Recipe index ready: {len(documents):,} recipes")
    print("Document hash:", fingerprint)


if __name__ == "__main__":
    main()