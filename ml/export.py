"""Export trained YOLO classification weights to NCNN format for Raspberry Pi."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = Path("config/settings.yaml")


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration at {config_path} must be a YAML mapping.")
    return data


def export_to_ncnn(
    config: dict[str, Any],
    weights_path: Path,
    destination: Path | None = None,
) -> Path:
    """Export PyTorch `.pt` checkpoint to NCNN directory under `models/`."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    if not weights_path.exists():
        raise FileNotFoundError(f"Trained weights not found at {weights_path}")

    ml_cfg = config["ml"]
    imgsz = int(ml_cfg["image_size"])
    target_dir = destination or Path(ml_cfg["exported_model_path"])
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Exporting %s to NCNN (imgsz=%d)...", weights_path, imgsz)
    model = YOLO(str(weights_path))
    exported = Path(model.export(format="ncnn", imgsz=imgsz))

    if exported.resolve() != target_dir.resolve():
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.copytree(exported, target_dir)
        logger.info("Copied exported NCNN model from %s to %s", exported, target_dir)
    else:
        logger.info("Exported NCNN model available at %s", target_dir)

    return target_dir


def main() -> None:
    """CLI entry point for NCNN export."""
    parser = argparse.ArgumentParser(description="Export trained waste classifier to NCNN.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    logging.basicConfig(
        level=cfg.get("logging", {}).get("level", "INFO"),
        format=cfg.get("logging", {}).get("format", "%(levelname)s | %(message)s"),
    )

    default_weights = Path(cfg["paths"]["runs_dir"]) / "waste_cls" / "weights" / "best.pt"
    weights_path = args.weights or default_weights
    export_to_ncnn(cfg, weights_path=weights_path, destination=args.output)


if __name__ == "__main__":
    main()
