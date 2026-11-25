"""Typed configuration shared by data, training and evaluation stages."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

@dataclass(frozen=True)
class DataConfig:
    path: Path = ROOT / "data" / "ff10_daily.csv"
    window: int = 60
    train_fraction: float = 0.70
    validation_fraction: float = 0.15

@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    epochs: int = 20
    batch_size: int = 256
    learning_rate: float = 2e-4
    scenarios: int = 500
    checkpoint: Path = ROOT / "artifacts" / "cfm.pt"
