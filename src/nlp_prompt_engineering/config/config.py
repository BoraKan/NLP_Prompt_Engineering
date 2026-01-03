# src/nlp_prompt_engineering/config/config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

# Technical terms:
# - Root / project root -> Proje kök dizini
# - Dataset split -> Veri bölümü (train/validation/test)
# - Seed -> Rastgelelik tohumu
# - JSONL (JSON Lines) -> Satır satır JSON


def get_project_root() -> Path:
    """
    Returns the project root (the folder that contains: .venv, src, data, results, readme.md).
    This file is located at: <root>/src/nlp_prompt_engineering/config/config.py
    So we go up 4 levels to reach <root>.
    """
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ProjectConfig:
    # Dataset1 source (Hugging Face dataset id)
    dataset1_name: str = "tner/ontonotes5"
    dataset1_split: str = "train"

    # How many samples (rows) to take for Dataset1
    dataset1_sample_size: int = 150

    # Filter to keep sequences manageable (tokens per sample)
    min_tokens: int = 5
    max_tokens: int = 60

    # Reproducibility
    seed: int = 42

    # Allowed project labels
    allowed_labels: Tuple[str, ...] = ("O", "Person", "Location", "Organization", "Time", "Currency")

    # Paths (computed)
    @property
    def root_dir(self) -> Path:
        return get_project_root()

    @property
    def data_dir(self) -> Path:
        return self.root_dir / "data"

    @property
    def results_dir(self) -> Path:
        return self.root_dir / "results"

    @property
    def dataset1_out_dir(self) -> Path:
        return self.data_dir / "dataset1"

    @property
    def dataset1_out_path(self) -> Path:
        return self.dataset1_out_dir / "dataset1_150.jsonl"
