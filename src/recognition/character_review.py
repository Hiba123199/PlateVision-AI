"""Apply visually verified training labels while retaining the source manifest."""

from __future__ import annotations

import csv
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from src.segmentation.char_labeler import VALID_CLASSES


def apply_training_review(chars_root: Path, project_root: Path) -> dict[str, int]:
    """Materialize reviewed samples; unchanged validation files retain their original labels."""
    review_path = chars_root / "pre_phase8_train_review.csv"
    with review_path.open(newline="", encoding="utf-8") as stream:
        reviews = {row["plate"]: row["labels_by_crop_index"] for row in csv.DictReader(stream)}
    with (chars_root / "manual_validation.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "train"
                and Path(row["plate_file"]).stem in reviews]

    changes = Counter()
    indices = set()
    pending = []
    for row in rows:
        plate = Path(row["plate_file"]).stem
        index = int(row["char_index"])
        key = (plate, index)
        if key in indices or index >= len(reviews[plate]):
            raise ValueError(f"Invalid review index: {key}")
        indices.add(key)
        verified = reviews[plate][index]
        if verified == "?":
            continue
        source = project_root / row["image_path"]
        original = row["corrected_label"] or row["easyocr_pred"]
        was_training = source.parent.parent == chars_root / "train"
        if row["corrected_label"] and verified != original:
            raise ValueError(f"Review conflicts with a prior manual label: {source}")
        if verified == "-":
            if not was_training:
                continue
            target = chars_root / "review_queue" / "train" / f'{row["sample_id"]}_artifact.png'
            changes["removed_artifacts"] += 1
        elif verified in VALID_CLASSES:
            if was_training and verified == original:
                continue
            target = chars_root / "train" / verified / f'{row["sample_id"]}_reviewed_{verified}.png'
            changes["relabeled" if was_training else "promoted"] += 1
        else:
            raise ValueError(f"Invalid reviewed label: {verified}")
        if not source.is_file() and not target.is_file():
            raise FileNotFoundError(source)
        pending.append((source, target, was_training))

    expected = {(plate, i) for plate, labels in reviews.items() for i in range(len(labels))}
    if indices != expected:
        raise ValueError(f"Review does not match the crop manifest: {sorted(expected - indices)}")
    for source, target, _ in pending:
        if source.is_file() and target.is_file() and source.read_bytes() != target.read_bytes():
            raise ValueError(f"Conflicting reviewed crop: {target}")
    with tempfile.TemporaryDirectory(dir=chars_root) as directory:
        staged = Path(directory) / "crop.png"
        for source, target, was_training in pending:
            if not source.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file():
                shutil.copy2(source, staged)
                os.replace(staged, target)
            if was_training:
                source.unlink()
    return {"reviewed": sum(label != "?" for labels in reviews.values() for label in labels),
            **changes}
