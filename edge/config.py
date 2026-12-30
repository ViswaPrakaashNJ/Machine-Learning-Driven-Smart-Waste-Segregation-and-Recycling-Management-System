"""Configuration loader and validation for the edge runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"


def load_settings(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and lightly validate `config/settings.yaml`."""
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Settings file must be a YAML mapping: {config_path}")

    required_keys = ("classes", "bins", "class_to_bin", "decision", "hardware", "api", "paths")
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise ValueError(f"Missing required config sections in {config_path}: {missing}")

    bins = set(data["bins"])
    for cls_name, bin_name in data["class_to_bin"].items():
        if bin_name not in bins:
            raise ValueError(
                f"Class '{cls_name}' maps to unknown bin '{bin_name}' (valid bins: {sorted(bins)})"
            )

    reject_bin = data["decision"]["reject_bin"]
    if reject_bin not in bins:
        raise ValueError(f"Reject bin '{reject_bin}' is not in configured bins: {sorted(bins)}")

    return data
