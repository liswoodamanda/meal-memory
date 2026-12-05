"""Semantic recipe retrieval for Meal Memory.

AI attribution: Drafted with assistance from OpenAI ChatGPT.
"""

import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


def recipe_url(raw_link):
    """Return an HTTP(S) source URL, without claiming it is still live."""
    link = str(raw_link).strip()
    if not link:
        return None

    if "://" not in link:
        link = "https://" + link

    try:
        parsed = urlsplit(link)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            return None
    except ValueError:
        return None

    return link


class RecipeSearcher:
    """Load matching recipe documents and normalized embeddings."""

    def __init__(self, project_root, device="cpu"):
        index_dir = (
            Path(project_root) / "data" / "recipe_index"
        )

        with (index_dir / "index_metadata_v1.json").open() as file:
            self.metadata = json.load(file)

        self.documents = pd.read_json(
            index_dir / "recipe_documents_v1.jsonl",
            orient="records",
            lines=True,
        )

        self.embeddings = np.load(
            index_dir / "recipe_embeddings_v1.npy",
            allow_pickle=False,
        )

        ordered_text = self.documents[
            ["recipe_id", "search_text"]
        ].to_dict("records")

        actual_hash = hashlib.sha256(
            json.dumps(
                ordered_text,
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        if actual_hash != self.metadata["ordered_documents_sha256"]:
            raise ValueError("Recipe documents do not match index metadata.")

        expected_shape = (
            self.metadata["recipe_count"],
            self.metadata["embedding_dimension"],
        )

        if self.embeddings.shape != expected_shape:
            raise ValueError("Unexpected embedding dimensions.")

        if len(self.documents) != expected_shape[0]:
            raise ValueError("Recipe and embedding counts differ.")

        if not self.documents["recipe_id"].is_unique:
            raise ValueError("Duplicate recipe IDs found.")

        if not np.isfinite(self.embeddings).all():
            raise ValueError("Invalid embedding values.")

        if not np.allclose(
            np.linalg.norm(self.embeddings, axis=1),
            1.0,
            atol=1e-4,
        ):
            raise ValueError("Recipe embeddings must be normalized.")

        self.model = SentenceTransformer(
            self.metadata["embedding_model"],
            device=device,
        )
        self.model.max_seq_length = self.metadata[
            "max_sequence_length"
        ]

    def search(self, confirmed_dish, preferences="", top_k=5):
        """Retrieve related recipes using the user-confirmed dish."""
        dish = confirmed_dish.strip()
        if not dish:
            raise ValueError("Confirm or enter a dish name first.")

        if not 1 <= top_k <= len(self.documents):
            raise ValueError("Invalid number of search results.")

        query = dish
        if preferences.strip():
            query += " " + preferences.strip()

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]

        if not np.isfinite(query_embedding).all():
            raise RuntimeError("Invalid query embedding.")

        scores = self.embeddings @ query_embedding
        order = np.argsort(-scores, kind="stable")[:top_k]

        results = []
        for index in order:
            recipe = self.documents.iloc[int(index)].to_dict()
            recipe["similarity"] = float(scores[index])
            recipe["source_url"] = recipe_url(
                recipe.get("source_link_raw", "")
            )
            results.append(recipe)

        return results
