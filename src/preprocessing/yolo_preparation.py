"""Dataset splitting (leakage-free), YOLO conversion, preprocessing export, and validation."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.preprocessing.dataset_explorer import (
    compute_dhash,
    compute_md5,
    discover_raw_files,
    parse_voc_xml,
)
from src.preprocessing.image_preprocessing import (
    apply_morphology,
    letterbox_image,
    preprocess_image,
    transform_bboxes_letterbox,
    xyxy_to_yolo,
    yolo_to_xyxy,
)
from src.utils import load_config, resolve_path, set_seed


def _build_leakage_free_groups(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group records that share identical MD5 or perceptual dHash so splits never leak duplicates."""
    parent = list(range(len(records)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_md5: dict[str, list[int]] = defaultdict(list)
    by_dhash: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_md5[rec["md5"]].append(idx)
        by_dhash[rec["dhash"]].append(idx)

    for indices in list(by_md5.values()) + list(by_dhash.values()):
        for idx in indices[1:]:
            union(indices[0], idx)

    groups_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        groups_map[find(idx)].append(rec)

    return [groups_map[k] for k in sorted(groups_map)]


def split_groups(
    groups: list[list[dict[str, Any]]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically assign duplicate-safe groups into train/val/test splits."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups)).tolist()
    shuffled = [groups[i] for i in order]

    total_items = sum(len(g) for g in shuffled)
    target_train = round(total_items * train_ratio)
    target_val = round(total_items * val_ratio)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for grp in shuffled:
        if len(splits["train"]) < target_train:
            splits["train"].extend(grp)
        elif len(splits["val"]) < target_val:
            splits["val"].extend(grp)
        else:
            splits["test"].extend(grp)

    return splits


def prepare_yolo_dataset(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Prepare 320x320 preprocessed images, YOLO labels, splits, data.yaml, and comparisons."""
    if config is None:
        config = load_config()

    seed = int(config["project"]["seed"])
    set_seed(seed)

    raw_dir = resolve_path(config["paths"]["raw_dir"])
    processed_dir = resolve_path(config["paths"]["processed_dir"])
    yolo_dir = resolve_path(config["paths"]["yolo_dir"])
    figures_dir = resolve_path(config["paths"]["figures_dir"])
    reports_dir = resolve_path(config["paths"]["reports_dir"])

    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Clean previous generated split subdirectories (keep .gitkeep)
    for base_dir in (processed_dir, yolo_dir):
        for sub in ("images", "labels", "train", "val", "test"):
            target = base_dir / sub
            if target.exists():
                shutil.rmtree(target)

    image_exts = tuple(config["dataset"]["image_extensions"])
    image_files, annotation_files, _ = discover_raw_files(raw_dir, image_exts)
    img_by_stem = {p.stem: p for p in image_files}
    ann_by_stem = {p.stem: p for p in annotation_files if p.suffix.lower() == ".xml"}

    class_map_cfg: dict[int, str] = {int(k): str(v) for k, v in config["dataset"]["classes"].items()}
    name_to_id: dict[str, int] = {name: cid for cid, name in class_map_cfg.items()}

    target_size = (
        int(config["preprocessing"]["target_size"][0]),
        int(config["preprocessing"]["target_size"][1]),
    )
    letterbox_color = tuple(int(c) for c in config["preprocessing"]["letterbox_color"])
    morph_cfg = config["preprocessing"]["morphology"]
    apply_open = bool(morph_cfg["apply_opening"])
    apply_close = bool(morph_cfg["apply_closing"])
    kernel_size = (int(morph_cfg["kernel_size"][0]), int(morph_cfg["kernel_size"][1]))
    kernel_shape = str(morph_cfg["kernel_shape"])
    morph_iters = int(morph_cfg["iterations"])

    records: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for stem in sorted(set(img_by_stem) & set(ann_by_stem)):
        img_path = img_by_stem[stem]
        ann_path = ann_by_stem[stem]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            skipped.append({"stem": stem, "reason": "Unreadable image"})
            continue

        try:
            parsed = parse_voc_xml(ann_path)
        except Exception as exc:
            skipped.append({"stem": stem, "reason": f"XML parse error: {exc}"})
            continue

        boxes_xyxy: list[list[float]] = []
        class_ids: list[int] = []
        for obj in parsed["objects"]:
            cname = obj["name"]
            if cname not in name_to_id:
                new_id = len(name_to_id)
                name_to_id[cname] = new_id
                class_map_cfg[new_id] = cname
            xmin, ymin, xmax, ymax = obj["xmin"], obj["ymin"], obj["xmax"], obj["ymax"]
            if xmax > xmin and ymax > ymin:
                boxes_xyxy.append([xmin, ymin, xmax, ymax])
                class_ids.append(name_to_id[cname])

        if not boxes_xyxy:
            skipped.append({"stem": stem, "reason": "No valid bounding boxes"})
            continue

        records.append(
            {
                "stem": stem,
                "img_path": img_path,
                "ann_path": ann_path,
                "boxes_xyxy": boxes_xyxy,
                "class_ids": class_ids,
                "md5": compute_md5(img_path),
                "dhash": compute_dhash(img),
            }
        )

    groups = _build_leakage_free_groups(records)
    ratios = config["dataset"]["split_ratios"]
    splits = split_groups(
        groups,
        train_ratio=float(ratios["train"]),
        val_ratio=float(ratios["val"]),
        test_ratio=float(ratios["test"]),
        seed=seed,
    )

    manifest: dict[str, Any] = {
        "seed": seed,
        "target_size": list(target_size),
        "morphology": morph_cfg,
        "skipped": skipped,
        "splits": {},
    }

    comparison_samples: list[dict[str, Any]] = []
    comparison_seen_dhashes: set[str] = set()

    for split_name, split_records in splits.items():
        yolo_img_dir = yolo_dir / "images" / split_name
        yolo_lbl_dir = yolo_dir / "labels" / split_name
        proc_img_dir = processed_dir / split_name / "images"
        yolo_img_dir.mkdir(parents=True, exist_ok=True)
        yolo_lbl_dir.mkdir(parents=True, exist_ok=True)
        proc_img_dir.mkdir(parents=True, exist_ok=True)

        split_items: list[dict[str, Any]] = []
        for rec in split_records:
            raw_img = cv2.imread(str(rec["img_path"]), cv2.IMREAD_COLOR)
            processed_img, tf = preprocess_image(
                raw_img,
                target_size=target_size,
                letterbox_color=letterbox_color,
                apply_opening=apply_open,
                apply_closing=apply_close,
                kernel_size=kernel_size,
                kernel_shape=kernel_shape,
                morph_iterations=morph_iters,
            )

            transformed_boxes = transform_bboxes_letterbox(rec["boxes_xyxy"], tf)
            yolo_lines: list[str] = []
            for cid, box in zip(rec["class_ids"], transformed_boxes):
                c, xc, yc, w, h = xyxy_to_yolo(
                    box,
                    img_width=target_size[0],
                    img_height=target_size[1],
                    class_id=cid,
                )
                yolo_lines.append(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

            out_img_name = f"{rec['stem']}.png"
            out_lbl_name = f"{rec['stem']}.txt"

            cv2.imwrite(str(yolo_img_dir / out_img_name), processed_img)
            cv2.imwrite(str(proc_img_dir / out_img_name), processed_img)
            (yolo_lbl_dir / out_lbl_name).write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

            split_items.append(
                {
                    "stem": rec["stem"],
                    "md5": rec["md5"],
                    "dhash": rec["dhash"],
                    "orig_size": [tf.orig_width, tf.orig_height],
                    "num_boxes": len(transformed_boxes),
                    "transformed_boxes_xyxy": transformed_boxes,
                }
            )

            if (
                split_name == "train"
                and len(comparison_samples) < 4
                and rec["dhash"] not in comparison_seen_dhashes
            ):
                comparison_seen_dhashes.add(rec["dhash"])
                comparison_samples.append(
                    {
                        "stem": rec["stem"],
                        "raw_img": raw_img,
                        "raw_boxes": rec["boxes_xyxy"],
                        "target_size": target_size,
                        "letterbox_color": letterbox_color,
                        "transformed_boxes": transformed_boxes,
                        "kernel_size": kernel_size,
                        "kernel_shape": kernel_shape,
                        "morph_iters": morph_iters,
                    }
                )

        manifest["splits"][split_name] = {
            "count": len(split_items),
            "items": split_items,
        }

    # Write data.yaml using relative paths for YOLOv8
    data_yaml_path = yolo_dir / "data.yaml"
    data_yaml_content = {
        "path": str(config["paths"]["yolo_dir"]).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_map_cfg),
        "names": {int(k): str(v) for k, v in sorted(class_map_cfg.items())},
    }
    with data_yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml_content, f, sort_keys=False, allow_unicode=True)

    manifest_path = processed_dir / "split_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    _plot_preprocessing_comparison(
        samples=comparison_samples,
        output_path=figures_dir / "preprocessing_comparison.png",
    )

    return manifest


def _draw_boxes(img_bgr: np.ndarray, boxes: list[list[float]], color: tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """Draw [xmin, ymin, xmax, ymax] bounding boxes on a BGR image copy."""
    vis = img_bgr.copy()
    for box in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
    return vis


def _plot_preprocessing_comparison(samples: list[dict[str, Any]], output_path: Path) -> None:
    """Visualize raw vs 320x320 letterboxed vs morphological opening/closing comparisons."""
    if not samples:
        return

    rows = len(samples)
    cols = 5
    fig, axes = plt.subplots(rows, cols, figsize=(20, 4 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.suptitle("Preprocessing Comparison: Raw vs 320x320 Letterbox & Morphological Ops", fontsize=14, fontweight="bold")

    col_titles = [
        "1. Raw + GT BBox",
        "2. Letterbox 320x320 + Adapted BBox",
        "3. Morph Opening (3x3)",
        "4. Morph Closing (3x3)",
        "5. Opening + Closing (3x3)",
    ]

    for r, smp in enumerate(samples):
        raw_vis = _draw_boxes(smp["raw_img"], smp["raw_boxes"], (0, 255, 0))
        lb_img, _ = letterbox_image(smp["raw_img"], smp["target_size"], smp["letterbox_color"])
        lb_vis = _draw_boxes(lb_img, smp["transformed_boxes"], (0, 255, 0))
        open_img = apply_morphology(
            lb_img, apply_opening=True, apply_closing=False,
            kernel_size=smp["kernel_size"], kernel_shape=smp["kernel_shape"], iterations=smp["morph_iters"],
        )
        close_img = apply_morphology(
            lb_img, apply_opening=False, apply_closing=True,
            kernel_size=smp["kernel_size"], kernel_shape=smp["kernel_shape"], iterations=smp["morph_iters"],
        )
        both_img = apply_morphology(
            lb_img, apply_opening=True, apply_closing=True,
            kernel_size=smp["kernel_size"], kernel_shape=smp["kernel_shape"], iterations=smp["morph_iters"],
        )

        panels = [
            raw_vis,
            lb_vis,
            _draw_boxes(open_img, smp["transformed_boxes"], (0, 255, 0)),
            _draw_boxes(close_img, smp["transformed_boxes"], (0, 255, 0)),
            _draw_boxes(both_img, smp["transformed_boxes"], (0, 255, 0)),
        ]
        for c, panel_bgr in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB))
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(smp["stem"], fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def validate_yolo_dataset(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate YOLO labels, image-label matching, zero leakage across splits, and data.yaml."""
    if config is None:
        config = load_config()

    yolo_dir = resolve_path(config["paths"]["yolo_dir"])
    processed_dir = resolve_path(config["paths"]["processed_dir"])
    figures_dir = resolve_path(config["paths"]["figures_dir"])
    reports_dir = resolve_path(config["paths"]["reports_dir"])

    target_w, target_h = (
        int(config["preprocessing"]["target_size"][0]),
        int(config["preprocessing"]["target_size"][1]),
    )

    data_yaml_path = yolo_dir / "data.yaml"
    if not data_yaml_path.exists():
        raise FileNotFoundError(f"Missing YOLO data.yaml at {data_yaml_path}")

    with data_yaml_path.open("r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    manifest_path = processed_dir / "split_manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    split_stems: dict[str, set[str]] = {}
    split_md5s: dict[str, set[str]] = {}
    split_dhashes: dict[str, set[str]] = {}
    split_reports: dict[str, Any] = {}
    errors: list[str] = []
    sample_vis_items: list[tuple[str, Path, Path]] = []

    for split_name in ("train", "val", "test"):
        img_dir = yolo_dir / "images" / split_name
        lbl_dir = yolo_dir / "labels" / split_name

        imgs = sorted(img_dir.glob("*.png"))
        lbls = sorted(lbl_dir.glob("*.txt"))
        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}

        missing_lbl = sorted(img_stems - lbl_stems)
        missing_img = sorted(lbl_stems - img_stems)
        if missing_lbl:
            errors.append(f"{split_name}: missing labels for {missing_lbl}")
        if missing_img:
            errors.append(f"{split_name}: missing images for {missing_img}")

        manifest_items = {it["stem"]: it for it in manifest["splits"][split_name]["items"]}
        split_stems[split_name] = img_stems
        split_md5s[split_name] = {it["md5"] for it in manifest_items.values()}
        split_dhashes[split_name] = {it["dhash"] for it in manifest_items.values()}

        total_boxes = 0
        max_roundtrip_err = 0.0
        bad_dims = 0
        bad_labels = 0

        for stem in sorted(img_stems & lbl_stems):
            img_path = img_dir / f"{stem}.png"
            lbl_path = lbl_dir / f"{stem}.txt"

            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None or img.shape != (target_h, target_w, 3):
                bad_dims += 1
                errors.append(f"{split_name}/{stem}: unexpected image shape {None if img is None else img.shape}")
                continue

            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                bad_labels += 1
                errors.append(f"{split_name}/{stem}: empty label file")
                continue

            expected_boxes = manifest_items.get(stem, {}).get("transformed_boxes_xyxy", [])
            if len(lines) != len(expected_boxes):
                bad_labels += 1
                errors.append(f"{split_name}/{stem}: box count mismatch ({len(lines)} vs {len(expected_boxes)})")

            for idx, ln in enumerate(lines):
                parts = ln.split()
                if len(parts) != 5:
                    bad_labels += 1
                    errors.append(f"{split_name}/{stem}: invalid YOLO line '{ln}'")
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = (float(v) for v in parts[1:])
                if cid not in data_cfg["names"]:
                    bad_labels += 1
                    errors.append(f"{split_name}/{stem}: unknown class_id {cid}")
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    bad_labels += 1
                    errors.append(f"{split_name}/{stem}: out-of-range YOLO coords {xc, yc, bw, bh}")
                if idx < len(expected_boxes):
                    rec_box = yolo_to_xyxy((xc, yc, bw, bh), target_w, target_h)
                    err = float(np.max(np.abs(np.asarray(rec_box) - np.asarray(expected_boxes[idx]))))
                    max_roundtrip_err = max(max_roundtrip_err, err)
                total_boxes += 1

            if len(sample_vis_items) < 9 and (split_name in ("train", "val", "test")):
                # Collect up to 3 samples per split
                split_collected = sum(1 for s, _, _ in sample_vis_items if s == split_name)
                if split_collected < 3:
                    sample_vis_items.append((split_name, img_path, lbl_path))

        split_reports[split_name] = {
            "images_count": len(imgs),
            "labels_count": len(lbls),
            "total_boxes": total_boxes,
            "missing_labels": missing_lbl,
            "missing_images": missing_img,
            "bad_image_dimensions": bad_dims,
            "bad_labels": bad_labels,
            "max_roundtrip_pixel_error": round(max_roundtrip_err, 6),
        }

    # Check leakage across splits
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    leakage_check: dict[str, Any] = {}
    for a, b in pairs:
        stem_overlap = sorted(split_stems[a] & split_stems[b])
        md5_overlap = sorted(split_md5s[a] & split_md5s[b])
        dhash_overlap = sorted(split_dhashes[a] & split_dhashes[b])
        leakage_check[f"{a}_vs_{b}"] = {
            "stem_overlap": len(stem_overlap),
            "md5_overlap": len(md5_overlap),
            "dhash_overlap": len(dhash_overlap),
        }
        if stem_overlap or md5_overlap or dhash_overlap:
            errors.append(f"Leakage detected between {a} and {b}: {leakage_check[f'{a}_vs_{b}']}")

    total_imgs = sum(split_reports[s]["images_count"] for s in ("train", "val", "test"))
    validation_summary = {
        "status": "PASSED" if not errors else "FAILED",
        "data_yaml_path": str(data_yaml_path.relative_to(resolve_path("."))),
        "data_yaml_content": data_cfg,
        "total_images_prepared": total_imgs,
        "split_percentages": {
            s: round(100.0 * split_reports[s]["images_count"] / total_imgs, 2) if total_imgs else 0.0
            for s in ("train", "val", "test")
        },
        "splits": split_reports,
        "leakage_check": leakage_check,
        "errors": errors,
    }

    _plot_yolo_validation_samples(sample_vis_items, figures_dir / "yolo_validation_samples.png", target_w, target_h)

    report_path = reports_dir / "validation_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(validation_summary, f, indent=2, ensure_ascii=False)

    return validation_summary


def _plot_yolo_validation_samples(
    items: list[tuple[str, Path, Path]],
    output_path: Path,
    img_w: int,
    img_h: int,
) -> None:
    """Plot YOLO images read back from disk with reconstructed bounding boxes from .txt labels."""
    if not items:
        return

    cols = 3
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 4.2 * rows))
    axes_flat = np.atleast_1d(axes).flatten()
    fig.suptitle("YOLO Dataset Validation — Reconstructed Boxes from Disk (.txt Labels)", fontsize=13, fontweight="bold")

    for idx, ax in enumerate(axes_flat):
        if idx >= len(items):
            ax.axis("off")
            continue
        split_name, img_path, lbl_path = items[idx]
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        boxes: list[list[float]] = []
        for ln in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) == 5:
                xmin, ymin, xmax, ymax = yolo_to_xyxy([float(x) for x in parts[1:]], img_w, img_h)
                boxes.append([xmin, ymin, xmax, ymax])
        vis = _draw_boxes(img_bgr, boxes, (0, 255, 255))
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"[{split_name}] {img_path.stem} ({len(boxes)} box)", fontsize=9.5)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    prepare_yolo_dataset()
    summary = validate_yolo_dataset()
    print(json.dumps(summary, indent=2))
