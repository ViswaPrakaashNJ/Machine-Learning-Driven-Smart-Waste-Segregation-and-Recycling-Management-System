"""Tests for dataset preparation, deduplication, and group-aware splitting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ml.prepare_data import infer_object_group, prepare_dataset


def _write_pattern_image(path: Path, seed: int, size: tuple[int, int] = (64, 64)) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def test_infer_object_group_supports_subdirs_and_prefixes(tmp_path: Path) -> None:
    class_dir = tmp_path / "plastic"
    assert infer_object_group(class_dir, class_dir / "bottle01" / "shot_a.jpg") == "bottle01"
    assert infer_object_group(class_dir, class_dir / "bottle02_001.jpg") == "bottle02"
    assert infer_object_group(class_dir, class_dir / "cup-03.jpg") == "cup"
    assert infer_object_group(class_dir, class_dir / "standalone.jpg") == "standalone"


def test_prepare_dataset_deduplicates_and_keeps_groups_together(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    classes = ["plastic", "paper"]

    # Create 4 distinct object groups for plastic, 2 frames per object.
    for obj_idx in range(1, 5):
        for shot_idx in range(1, 3):
            _write_pattern_image(
                raw_dir / "plastic" / f"obj{obj_idx}_{shot_idx}.png",
                seed=obj_idx * 100 + shot_idx,
            )

    # Exact duplicate of obj1_1.png
    dup_src = raw_dir / "plastic" / "obj1_1.png"
    dup_dst = raw_dir / "plastic" / "obj9_1.png"
    dup_dst.write_bytes(dup_src.read_bytes())

    # Corrupt file & tiny image should be skipped.
    (raw_dir / "paper").mkdir(parents=True, exist_ok=True)
    (raw_dir / "paper" / "corrupt.png").write_bytes(b"not an image")
    _write_pattern_image(raw_dir / "paper" / "tiny.png", seed=999, size=(8, 8))

    summary = prepare_dataset(
        raw_dir=raw_dir,
        processed_dir=out_dir,
        classes=classes,
        split_ratios={"train": 0.5, "val": 0.25, "test": 0.25},
        allowed_extensions=[".png", ".jpg"],
        min_image_side_px=32,
        seed=42,
        enable_perceptual_hash=True,
        max_hamming_distance=4,
    )

    assert summary.exact_duplicates_dropped == 1
    assert summary.corrupt_or_small_skipped == 2
    assert (out_dir / "manifest.json").exists()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["exact_duplicates_dropped"] == 1

    # Verify no plastic object group appears in more than one split.
    group_to_splits: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        for img in (out_dir / split / "plastic").iterdir():
            group_prefix = img.name.split("_")[0]
            group_to_splits.setdefault(group_prefix, set()).add(split)
    for group_prefix, splits in group_to_splits.items():
        assert len(splits) == 1, f"Group {group_prefix} leaked across splits: {splits}"
