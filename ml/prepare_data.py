"""Clean, deduplicate, and group-split raw waste images into train/val/test folders."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config/settings.yaml")
_OBJECT_PREFIX_RE = re.compile(r"^(.+?)[-_](?:frame|img|view|shot)?\d+$", re.IGNORECASE)


@dataclass(frozen=True)
class ImageRecord:
    """Validated image metadata used for deduplication and splitting."""

    source_path: Path
    class_name: str
    group_id: str
    sha256: str
    dhash: int | None
    width: int
    height: int


@dataclass
class PrepareSummary:
    """Statistics emitted by dataset preparation."""

    total_scanned: int
    corrupt_or_small_skipped: int
    exact_duplicates_dropped: int
    near_duplicates_dropped: int
    unknown_class_dirs_skipped: list[str]
    splits: dict[str, dict[str, int]]
    groups_per_split: dict[str, int]


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration at {config_path} must be a YAML mapping.")
    return data


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for exact duplicate detection."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(a: int, b: int) -> int:
    """Return Hamming distance between two integer bit hashes."""
    return (a ^ b).bit_count()


def infer_object_group(class_dir: Path, image_path: Path) -> str:
    """Infer an object group identifier so multiple photos of one object stay together.

    Resolution order:
    1. If stored in `<class>/<object_id>/<file>`, use `<object_id>`.
    2. If filename matches `<object_id>_<index>` or `<object_id>-<index>`, use `<object_id>`.
    3. Otherwise fall back to the file stem.
    """
    rel_parts = image_path.relative_to(class_dir).parts
    if len(rel_parts) >= 2:
        return rel_parts[0]
    match = _OBJECT_PREFIX_RE.match(image_path.stem)
    if match:
        return match.group(1)
    return image_path.stem


def _assign_group_counts(num_groups: int, ratios: dict[str, float]) -> dict[str, int]:
    """Allocate integer group counts across splits without leaking groups."""
    ordered = ["train", "val", "test"]
    raw_total = sum(ratios[name] for name in ordered)
    if raw_total <= 0:
        raise ValueError("Split ratios must sum to a positive value.")

    normalized = {name: ratios[name] / raw_total for name in ordered}
    if num_groups == 0:
        return {name: 0 for name in ordered}
    if num_groups == 1:
        return {"train": 1, "val": 0, "test": 0}
    if num_groups == 2:
        return {"train": 1, "val": 0, "test": 1}

    counts = {name: int(num_groups * normalized[name]) for name in ordered}
    # Ensure at least one group per split when >= 3 groups exist.
    for name in ordered:
        if normalized[name] > 0 and counts[name] == 0:
            counts[name] = 1

    # Adjust rounding residual onto the largest split (train first).
    while sum(counts.values()) < num_groups:
        target = max(ordered, key=lambda n: normalized[n] * num_groups - counts[n])
        counts[target] += 1
    while sum(counts.values()) > num_groups:
        candidates = [n for n in ordered if counts[n] > 1]
        target = max(candidates, key=lambda n: counts[n] - normalized[n] * num_groups)
        counts[target] -= 1
    return counts


def split_records_by_group(
    records: list[ImageRecord],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, list[ImageRecord]]:
    """Split records by (class_name, group_id) so one object never spans multiple splits."""
    rng = random.Random(seed)
    by_class_group: dict[str, dict[str, list[ImageRecord]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        by_class_group[record.class_name][record.group_id].append(record)

    result: dict[str, list[ImageRecord]] = {"train": [], "val": [], "test": []}
    for class_name in sorted(by_class_group):
        group_ids = sorted(by_class_group[class_name].keys())
        rng.shuffle(group_ids)
        counts = _assign_group_counts(len(group_ids), ratios)

        idx = 0
        for split_name in ("train", "val", "test"):
            take = counts[split_name]
            for gid in group_ids[idx : idx + take]:
                result[split_name].extend(by_class_group[class_name][gid])
            idx += take
    return result


def prepare_dataset(
    raw_dir: Path,
    processed_dir: Path,
    classes: list[str],
    split_ratios: dict[str, float],
    allowed_extensions: list[str],
    min_image_side_px: int,
    seed: int,
    enable_perceptual_hash: bool = True,
    max_hamming_distance: int = 4,
    clean_output: bool = True,
) -> PrepareSummary:
    """Validate, deduplicate, and copy images into `train`/`val`/`test` class folders."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")

    allowed = {ext.lower() for ext in allowed_extensions}
    valid_classes = set(classes)
    unknown_dirs: list[str] = []

    seen_sha: set[str] = set()
    seen_dhash: dict[str, list[int]] = defaultdict(list)

    kept_records: list[ImageRecord] = []
    total_scanned = 0
    corrupt_or_small = 0
    exact_dups = 0
    near_dups = 0

    for entry in sorted(raw_dir.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name not in valid_classes:
            unknown_dirs.append(entry.name)
            logger.warning("Skipping unknown class directory: %s", entry.name)
            continue

        class_name = entry.name
        image_paths = sorted(
            p for p in entry.rglob("*") if p.is_file() and p.suffix.lower() in allowed
        )
        for img_path in image_paths:
            total_scanned += 1
            sha = compute_sha256(img_path)
            if sha in seen_sha:
                exact_dups += 1
                logger.debug("Exact duplicate dropped: %s", img_path)
                continue

            try:
                with Image.open(img_path) as img:
                    img.load()
                    width, height = img.size
                    if min(width, height) < min_image_side_px:
                        corrupt_or_small += 1
                        logger.debug("Image too small (%dx%d), skipped: %s", width, height, img_path)
                        continue
                    dhash = compute_dhash(img) if enable_perceptual_hash else None
            except (UnidentifiedImageError, OSError) as exc:
                corrupt_or_small += 1
                logger.warning("Unreadable image skipped (%s): %s", exc, img_path)
                continue

            if enable_perceptual_hash and dhash is not None:
                if any(
                    hamming_distance(dhash, prev) <= max_hamming_distance
                    for prev in seen_dhash[class_name]
                ):
                    near_dups += 1
                    logger.debug("Near-duplicate dropped: %s", img_path)
                    continue
                seen_dhash[class_name].append(dhash)

            seen_sha.add(sha)
            group_id = infer_object_group(entry, img_path)
            kept_records.append(
                ImageRecord(
                    source_path=img_path,
                    class_name=class_name,
                    group_id=group_id,
                    sha256=sha,
                    dhash=dhash,
                    width=width,
                    height=height,
                )
            )

    if clean_output and processed_dir.exists():
        for split_name in ("train", "val", "test"):
            split_path = processed_dir / split_name
            if split_path.exists():
                shutil.rmtree(split_path)

    for split_name in ("train", "val", "test"):
        for class_name in classes:
            (processed_dir / split_name / class_name).mkdir(parents=True, exist_ok=True)

    split_map = split_records_by_group(kept_records, split_ratios, seed=seed)
    split_counts: dict[str, dict[str, int]] = {
        s: {c: 0 for c in classes} for s in ("train", "val", "test")
    }
    groups_per_split: dict[str, int] = {}

    for split_name, records in split_map.items():
        seen_groups: set[tuple[str, str]] = set()
        for record in records:
            seen_groups.add((record.class_name, record.group_id))
            dst_dir = processed_dir / split_name / record.class_name
            dst_name = f"{record.group_id}_{record.sha256[:8]}{record.source_path.suffix.lower()}"
            shutil.copy2(record.source_path, dst_dir / dst_name)
            split_counts[split_name][record.class_name] += 1
        groups_per_split[split_name] = len(seen_groups)

    summary = PrepareSummary(
        total_scanned=total_scanned,
        corrupt_or_small_skipped=corrupt_or_small,
        exact_duplicates_dropped=exact_dups,
        near_duplicates_dropped=near_dups,
        unknown_class_dirs_skipped=unknown_dirs,
        splits=split_counts,
        groups_per_split=groups_per_split,
    )

    manifest_path = processed_dir / "manifest.json"
    manifest_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    logger.info("Wrote dataset manifest to %s", manifest_path)
    return summary


def main() -> None:
    """CLI entry point for dataset preparation."""
    parser = argparse.ArgumentParser(description="Prepare waste classification dataset.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-clean", action="store_true", help="Do not wipe existing splits.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logging.basicConfig(
        level=cfg.get("logging", {}).get("level", "INFO"),
        format=cfg.get("logging", {}).get("format", "%(levelname)s | %(message)s"),
    )

    raw_dir = args.raw_dir or Path(cfg["paths"]["raw_data_dir"])
    processed_dir = args.output_dir or Path(cfg["paths"]["processed_data_dir"])
    ml_cfg = cfg["ml"]
    dedup_cfg = ml_cfg["dedup"]

    summary = prepare_dataset(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        classes=cfg["classes"],
        split_ratios=ml_cfg["split_ratios"],
        allowed_extensions=ml_cfg["allowed_extensions"],
        min_image_side_px=int(ml_cfg["min_image_side_px"]),
        seed=int(ml_cfg["seed"]),
        enable_perceptual_hash=bool(dedup_cfg["enable_perceptual_hash"]),
        max_hamming_distance=int(dedup_cfg["max_hamming_distance"]),
        clean_output=not args.no_clean,
    )

    logger.info(
        "Scanned=%d | Skipped=%d | ExactDups=%d | NearDups=%d",
        summary.total_scanned,
        summary.corrupt_or_small_skipped,
        summary.exact_duplicates_dropped,
        summary.near_duplicates_dropped,
    )
    if summary.total_scanned == 0:
        logger.warning(
            "No images found in %s. Place images under %s/<class_name>/ and re-run.",
            raw_dir,
            raw_dir,
        )


if __name__ == "__main__":
    main()
