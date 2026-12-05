"""Persistent personal meal storage for Meal Memory.

AI attribution: Drafted with assistance from OpenAI ChatGPT.
"""

import io
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from PIL import ImageOps


class MealStore:
    """Store meal photos and confirmed metadata in one SQLite database."""

    def __init__(self, storage_dir):
        storage_dir = Path(storage_dir)
        storage_dir.mkdir(parents=True, exist_ok=True)
        self.database_path = storage_dir / "meals.sqlite3"

        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS meals (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    dish TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    recipe_title TEXT NOT NULL,
                    recipe_json TEXT NOT NULL,
                    image_jpeg BLOB NOT NULL
                )
            """)

    def _connect(self):
        connection = sqlite3.connect(
            self.database_path,
            timeout=30,
        )
        connection.row_factory = sqlite3.Row
        return connection

    def save(self, image, dish, notes="", recipe=None):
        """Save a confirmed dish with its photo and optional recipe."""
        dish = dish.strip()
        if not dish:
            raise ValueError("A confirmed dish name is required.")

        recipe = dict(recipe) if recipe is not None else None
        recipe_json = json.dumps(
            recipe,
            ensure_ascii=False,
            allow_nan=False,
        )
        recipe_title = str(
            recipe.get("title", "") if recipe else ""
        )

        # Store a display-sized image without copying EXIF metadata.
        photo = ImageOps.exif_transpose(image).convert("RGB")
        photo.thumbnail((1600, 1600))

        buffer = io.BytesIO()
        photo.save(
            buffer,
            format="JPEG",
            quality=90,
            exif=b"",
        )

        meal_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO meals
                    (id, created_at, dish, notes, recipe_title,
                     recipe_json, image_jpeg)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meal_id,
                    created_at,
                    dish,
                    notes.strip(),
                    recipe_title,
                    recipe_json,
                    buffer.getvalue(),
                ),
            )

        return meal_id

    def list_meals(self, query=""):
        """Search confirmed dish names, notes, and saved recipe titles."""
        query = query.strip()

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, created_at, dish, notes, recipe_title
                FROM meals
                WHERE ? = ''
                   OR instr(
                       lower(dish || ' ' || notes || ' ' || recipe_title),
                       lower(?)
                   ) > 0
                ORDER BY created_at DESC, id DESC
                """,
                (query, query),
            ).fetchall()

        return [dict(row) for row in rows]

    def get(self, meal_id):
        """Retrieve one saved meal, including its photo and recipe."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM meals WHERE id = ?",
                (meal_id,),
            ).fetchone()

        if row is None:
            raise KeyError("Saved meal not found.")

        meal = dict(row)
        meal["recipe"] = json.loads(meal.pop("recipe_json"))
        return meal

    def export_database(self):
        """Return a consistent SQLite backup for personal download."""
        import tempfile

        with tempfile.TemporaryDirectory() as temporary:
            backup_path = Path(temporary) / "meal_memory.sqlite3"

            with self._connect() as source:
                with sqlite3.connect(backup_path) as destination:
                    source.backup(destination)

            return backup_path.read_bytes()
