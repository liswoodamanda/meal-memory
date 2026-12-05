"""Food recognition for Meal Memory.

AI attribution: Drafted with assistance from OpenAI ChatGPT.
"""

import json
from pathlib import Path

import torch
from PIL import ImageOps
from torch import nn
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights,
)


class FoodRecognizer:
    """Load the fixed food model and review threshold."""

    def __init__(self, project_root, device="cpu"):
        self.project_root = Path(project_root)
        self.device = torch.device(device)

        threshold_path = (
            self.project_root
            / "docs" / "results" / "review_threshold.json"
        )
        with threshold_path.open() as file:
            self.settings = json.load(file)

        checkpoint_path = (
            self.project_root / self.settings["checkpoint"]
        )
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        self.classes = checkpoint["classes"]
        assert self.classes == self.settings["classes"]
        assert checkpoint["class_to_idx"] == {
            name: index for index, name in enumerate(self.classes)
        }

        self.model = efficientnet_b0(weights=None)
        self.model.classifier[1] = nn.Linear(
            self.model.classifier[1].in_features,
            len(self.classes),
        )
        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )
        self.model = self.model.to(self.device).eval()

        self.preprocess = (
            EfficientNet_B0_Weights.DEFAULT.transforms()
        )
        self.threshold = float(self.settings["threshold"])

    def predict(self, image, top_k=3):
        """Return suggestions; every saved label needs confirmation."""
        if not 1 <= top_k <= len(self.classes):
            raise ValueError("Invalid number of suggestions.")

        # Honor phone-photo orientation before preprocessing.
        image = ImageOps.exif_transpose(image).convert("RGB")
        inputs = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = self.model(inputs)
            probabilities = logits.softmax(dim=1)[0]

        if not torch.isfinite(probabilities).all():
            raise RuntimeError("Model produced invalid probabilities.")

        scores, indices = probabilities.topk(top_k)

        suggestions = [
            {
                "class_name": self.classes[index],
                "display_name": self.classes[index].replace("_", " "),
                "score": float(score),
            }
            for score, index in zip(
                scores.cpu().tolist(),
                indices.cpu().tolist(),
            )
        ]

        return {
            "suggestions": suggestions,
            "needs_review": suggestions[0]["score"] < self.threshold,
            "requires_confirmation": True,
        }
