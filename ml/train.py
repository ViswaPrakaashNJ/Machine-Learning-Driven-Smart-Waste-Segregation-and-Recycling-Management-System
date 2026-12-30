"""Train an Ultralytics YOLO classification model on prepared waste images."""

from __future__ import annotations

import argparse
import logging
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


def _count_split_images(split_dir: Path, allowed_extensions: set[str]) -> int:
    if not split_dir.exists():
        return 0
    return sum(
        1 for p in split_dir.rglob("*") if p.is_file() and p.suffix.lower() in allowed_extensions
    )


def train_model(
    config: dict[str, Any],
    epochs: int | None = None,
    batch_size: int | None = None,
    device: str | None = None,
    run_name: str = "waste_cls",
) -> Path:
    """Train YOLO classification model using `train` and `val` splits only."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    ml_cfg = config["ml"]
    paths_cfg = config["paths"]
    data_dir = Path(paths_cfg["processed_data_dir"])
    runs_dir = Path(paths_cfg["runs_dir"])
    allowed = {ext.lower() for ext in ml_cfg["allowed_extensions"]}

    train_count = _count_split_images(data_dir / "train", allowed)
    val_count = _count_split_images(data_dir / "val", allowed)
    if train_count == 0 or val_count == 0:
        raise FileNotFoundError(
            f"Prepared dataset incomplete in {data_dir} (train={train_count}, val={val_count}). "
            "Run `python ml/prepare_data.py` after adding raw images."
        )

    base_model = ml_cfg["base_model"]
    target_epochs = int(epochs if epochs is not None else ml_cfg["epochs"])
    target_batch = int(batch_size if batch_size is not None else ml_cfg["batch_size"])
    target_device = device if device is not None else str(ml_cfg["device"])

    logger.info(
        "Starting training: model=%s data=%s train=%d val=%d epochs=%d batch=%d device=%s",
        base_model,
        data_dir,
        train_count,
        val_count,
        target_epochs,
        target_batch,
        target_device,
    )

    model = YOLO(base_model)
    results = model.train(
        data=str(data_dir),
        epochs=target_epochs,
        imgsz=int(ml_cfg["image_size"]),
        batch=target_batch,
        lr0=float(ml_cfg["learning_rate"]),
        patience=int(ml_cfg["patience"]),
        seed=int(ml_cfg["seed"]),
        device=target_device,
        project=str(runs_dir),
        name=run_name,
        exist_ok=True,
    )

    save_dir = Path(getattr(results, "save_dir", runs_dir / run_name))
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Expected trained weights not found at {best_weights}")

    logger.info("Training finished. Best weights saved at %s", best_weights)
    return best_weights


def main() -> None:
    """CLI entry point for model training."""
    parser = argparse.ArgumentParser(description="Train YOLO waste classifier.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--name", type=str, default="waste_cls")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logging.basicConfig(
        level=cfg.get("logging", {}).get("level", "INFO"),
        format=cfg.get("logging", {}).get("format", "%(levelname)s | %(message)s"),
    )
    train_model(
        cfg,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        run_name=args.name,
    )


if __name__ == "__main__":
    main()
