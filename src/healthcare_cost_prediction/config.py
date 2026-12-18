"""Configuration loading.

All run-time knobs (target column, categorical columns, leakage-guarded
columns, model hyper-parameters, CV settings) live in a YAML file so that no
dataset-specific value is hard-coded in the pipeline modules. Sensible
defaults matching the public *Medical Cost Personal* dataset are provided and
can be overridden per key by the YAML file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DatasetConfig:
    target_column: str = "charges"
    categorical_columns: list[str] = field(
        default_factory=lambda: ["sex", "smoker", "region"]
    )
    # Columns that are components of the target (observed costs). They must
    # never be used as features; listing them here makes the pipeline drop
    # them explicitly and audibly instead of silently leaking.
    leakage_columns: list[str] = field(default_factory=list)
    id_columns: list[str] = field(default_factory=list)


@dataclass
class ModelConfig:
    max_iter: int = 100
    learning_rate: float = 0.1
    max_leaf_nodes: int = 31
    random_state: int = 42


@dataclass
class CVConfig:
    n_splits: int = 5
    shuffle: bool = True
    random_state: int = 42


@dataclass
class Config:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    cv: CVConfig = field(default_factory=CVConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls(
            dataset=DatasetConfig(**raw.get("dataset", {})),
            model=ModelConfig(**raw.get("model", {})),
            cv=CVConfig(**raw.get("cv", {})),
        )
