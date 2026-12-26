"""Dataset exploration, integrity auditing, and visualization for PlateVision AI."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.utils import load_config, resolve_path, set_seed


def compute_md5(file_path: Path) -> str:
    """Compute MD5 hash of a file to detect exact image duplicates."""
    hasher = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(image: np.ndarray, hash_size: int = 8) -> str:
    """Compute a 64-bit difference perceptual hash (dHash) to detect near-duplicate images."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if val else "0" for val in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def parse_voc_xml(xml_path: Path) -> dict[str, Any]:
    """Parse a Pascal VOC XML annotation file and collect all tags and bounding boxes."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    all_tags = {elem.tag for elem in root.iter()}
    filename = root.findtext("filename")
    folder = root.findtext("folder")

    size_elem = root.find("size")
    xml_width = int(float(size_elem.findtext("width", "0"))) if size_elem is not None else 0
    xml_height = int(float(size_elem.findtext("height", "0"))) if size_elem is not None else 0
    xml_depth = int(float(size_elem.findtext("depth", "0"))) if size_elem is not None else 0

    objects: list[dict[str, Any]] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        xmin = float(bndbox.findtext("xmin", "0"))
        ymin = float(bndbox.findtext("ymin", "0"))
        xmax = float(bndbox.findtext("xmax", "0"))
        ymax = float(bndbox.findtext("ymax", "0"))
        extra_children = [
            child.tag
            for child in obj
            if child.tag not in {"name", "pose", "truncated", "occluded", "difficult", "bndbox"}
        ]
        objects.append(
            {
                "name": name,
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
                "extra_children": extra_children,
            }
        )

    return {
        "filename": filename,
        "folder": folder,
        "xml_width": xml_width,
        "xml_height": xml_height,
        "xml_depth": xml_depth,
        "objects": objects,
        "all_tags": sorted(all_tags),
    }


def _summarize_numeric(values: list[float]) -> dict[str, float]:
    """Return descriptive statistics for a list of numeric values."""
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p75": float(np.percentile(arr, 75)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr)),
    }


def discover_raw_files(
    raw_dir: Path,
    image_extensions: tuple[str, ...],
) -> tuple[list[Path], list[Path], dict[str, int]]:
    """Discover all image, annotation, and other files recursively inside raw_dir."""
    image_files: list[Path] = []
    annotation_files: list[Path] = []
    ext_counts: Counter[str] = Counter()

    ext_set = {e.lower() for e in image_extensions}
    ann_exts = {".xml", ".txt", ".json", ".csv"}

    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        ext = p.suffix.lower()
        if ext == ".zip":
            continue
        ext_counts[ext] += 1
        if ext in ext_set:
            image_files.append(p)
        elif ext in ann_exts:
            annotation_files.append(p)

    return image_files, annotation_files, dict(ext_counts)


def explore_dataset(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run comprehensive dataset audit, generate figures, and write exploration_stats.json."""
    if config is None:
        config = load_config()

    set_seed(int(config["project"]["seed"]))

    raw_dir = resolve_path(config["paths"]["raw_dir"])
    figures_dir = resolve_path(config["paths"]["figures_dir"])
    reports_dir = resolve_path(config["paths"]["reports_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    image_exts = tuple(config["dataset"]["image_extensions"])
    image_files, annotation_files, ext_counts = discover_raw_files(raw_dir, image_exts)

    # Check subdirectories in raw_dir
    subdirs = sorted([str(p.relative_to(raw_dir)) for p in raw_dir.rglob("*") if p.is_dir()])

    images_by_stem: dict[str, list[Path]] = {}
    for p in image_files:
        images_by_stem.setdefault(p.stem, []).append(p)

    anns_by_stem: dict[str, list[Path]] = {}
    for p in annotation_files:
        anns_by_stem.setdefault(p.stem, []).append(p)

    duplicate_image_stems = {k: [str(x) for x in v] for k, v in images_by_stem.items() if len(v) > 1}
    duplicate_ann_stems = {k: [str(x) for x in v] for k, v in anns_by_stem.items() if len(v) > 1}

    all_stems = sorted(set(images_by_stem) | set(anns_by_stem))
    missing_annotations = [stem for stem in sorted(images_by_stem) if stem not in anns_by_stem]
    missing_images = [stem for stem in sorted(anns_by_stem) if stem not in images_by_stem]
    matched_stems = [stem for stem in all_stems if stem in images_by_stem and stem in anns_by_stem]

    corrupted_images: list[dict[str, str]] = []
    corrupted_annotations: list[dict[str, str]] = []
    empty_annotations: list[str] = []
    out_of_bounds_boxes: list[dict[str, Any]] = []
    invalid_boxes: list[dict[str, Any]] = []
    size_mismatches: list[dict[str, Any]] = []

    img_widths: list[float] = []
    img_heights: list[float] = []
    img_aspects: list[float] = []
    img_channels: Counter[int] = Counter()

    bbox_widths: list[float] = []
    bbox_heights: list[float] = []
    bbox_areas: list[float] = []
    bbox_rel_areas: list[float] = []
    bbox_aspects: list[float] = []
    plates_per_image: list[float] = []

    class_counts: Counter[str] = Counter()
    all_xml_tags: set[str] = set()
    extra_object_tags: set[str] = set()

    md5_to_stems: dict[str, list[str]] = {}
    dhash_to_stems: dict[str, list[str]] = {}
    sample_records: list[dict[str, Any]] = []

    for stem in matched_stems:
        img_path = images_by_stem[stem][0]
        ann_path = anns_by_stem[stem][0]

        # Verify image integrity with PIL and OpenCV
        try:
            with Image.open(img_path) as pil_img:
                pil_img.verify()
        except Exception as exc:
            corrupted_images.append({"stem": stem, "path": str(img_path), "error": str(exc)})
            continue

        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img_bgr is None or img_bgr.size == 0:
            corrupted_images.append({"stem": stem, "path": str(img_path), "error": "cv2.imread returned None/empty"})
            continue

        h, w = img_bgr.shape[:2]
        c = 1 if img_bgr.ndim == 2 else img_bgr.shape[2]
        img_widths.append(float(w))
        img_heights.append(float(h))
        img_aspects.append(float(w / h))
        img_channels[int(c)] += 1

        md5_val = compute_md5(img_path)
        md5_to_stems.setdefault(md5_val, []).append(stem)

        bgr_for_hash = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR) if c == 4 else img_bgr
        dhash_val = compute_dhash(bgr_for_hash)
        dhash_to_stems.setdefault(dhash_val, []).append(stem)

        # Parse annotation
        if ann_path.suffix.lower() != ".xml":
            corrupted_annotations.append(
                {"stem": stem, "path": str(ann_path), "error": f"Unexpected format {ann_path.suffix}"}
            )
            continue

        try:
            parsed = parse_voc_xml(ann_path)
        except Exception as exc:
            corrupted_annotations.append({"stem": stem, "path": str(ann_path), "error": str(exc)})
            continue

        all_xml_tags.update(parsed["all_tags"])
        if parsed["xml_width"] != w or parsed["xml_height"] != h:
            size_mismatches.append(
                {
                    "stem": stem,
                    "actual": [w, h],
                    "xml": [parsed["xml_width"], parsed["xml_height"]],
                }
            )

        objs = parsed["objects"]
        if not objs:
            empty_annotations.append(stem)
        plates_per_image.append(float(len(objs)))

        valid_boxes_for_sample: list[dict[str, Any]] = []
        for obj in objs:
            class_counts[obj["name"]] += 1
            extra_object_tags.update(obj["extra_children"])
            xmin, ymin, xmax, ymax = obj["xmin"], obj["ymin"], obj["xmax"], obj["ymax"]

            if xmin < 0 or ymin < 0 or xmax > w or ymax > h:
                out_of_bounds_boxes.append(
                    {
                        "stem": stem,
                        "bbox": [xmin, ymin, xmax, ymax],
                        "img_size": [w, h],
                    }
                )
            if xmax <= xmin or ymax <= ymin:
                invalid_boxes.append({"stem": stem, "bbox": [xmin, ymin, xmax, ymax]})
                continue

            bw = xmax - xmin
            bh = ymax - ymin
            area = bw * bh
            bbox_widths.append(bw)
            bbox_heights.append(bh)
            bbox_areas.append(area)
            bbox_rel_areas.append(area / float(w * h))
            bbox_aspects.append(bw / bh)
            valid_boxes_for_sample.append(
                {"name": obj["name"], "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax}
            )

        sample_records.append(
            {
                "stem": stem,
                "img_path": img_path,
                "width": w,
                "height": h,
                "boxes": valid_boxes_for_sample,
            }
        )

    exact_duplicate_groups = [stems for stems in md5_to_stems.values() if len(stems) > 1]
    near_duplicate_groups = [stems for stems in dhash_to_stems.values() if len(stems) > 1]

    # Check if any character annotations exist in raw_dir or XML tags
    char_related_tags = sorted(
        t for t in all_xml_tags | extra_object_tags if any(k in t.lower() for k in ("char", "text", "ocr", "letter"))
    )
    has_character_annotations = bool(char_related_tags) or any(
        n in class_counts for n in ("char", "character", "letter", "digit")
    )

    stats: dict[str, Any] = {
        "raw_directory": str(raw_dir.relative_to(resolve_path("."))),
        "subdirectories": subdirs,
        "file_extensions": ext_counts,
        "counts": {
            "total_images": len(image_files),
            "total_annotations": len(annotation_files),
            "matched_pairs": len(matched_stems),
            "valid_readable_pairs": len(sample_records),
            "missing_annotations_count": len(missing_annotations),
            "missing_images_count": len(missing_images),
            "corrupted_images_count": len(corrupted_images),
            "corrupted_annotations_count": len(corrupted_annotations),
            "empty_annotations_count": len(empty_annotations),
            "out_of_bounds_boxes_count": len(out_of_bounds_boxes),
            "invalid_boxes_count": len(invalid_boxes),
            "xml_image_size_mismatches_count": len(size_mismatches),
            "total_bounding_boxes": int(sum(class_counts.values())),
        },
        "missing_annotations": missing_annotations,
        "missing_images": missing_images,
        "duplicate_image_stems": duplicate_image_stems,
        "duplicate_ann_stems": duplicate_ann_stems,
        "corrupted_images": corrupted_images,
        "corrupted_annotations": corrupted_annotations,
        "empty_annotations": empty_annotations,
        "out_of_bounds_boxes": out_of_bounds_boxes,
        "invalid_boxes": invalid_boxes,
        "size_mismatches": size_mismatches,
        "duplicate_analysis": {
            "exact_md5_duplicate_groups_count": len(exact_duplicate_groups),
            "exact_md5_duplicate_groups": exact_duplicate_groups,
            "perceptual_dhash_duplicate_groups_count": len(near_duplicate_groups),
            "perceptual_dhash_duplicate_groups": near_duplicate_groups,
        },
        "classes": dict(class_counts),
        "image_channels": {str(k): v for k, v in img_channels.items()},
        "xml_tags_observed": sorted(all_xml_tags),
        "has_character_annotations": has_character_annotations,
        "character_annotation_evidence": (
            "Character annotations detected."
            if has_character_annotations
            else "No character-level annotations or OCR text tags exist in the dataset; "
            "only plate-level bounding boxes are present."
        ),
        "image_statistics": {
            "width_px": _summarize_numeric(img_widths),
            "height_px": _summarize_numeric(img_heights),
            "aspect_ratio": _summarize_numeric(img_aspects),
        },
        "plate_bbox_statistics": {
            "plates_per_image": _summarize_numeric(plates_per_image),
            "width_px": _summarize_numeric(bbox_widths),
            "height_px": _summarize_numeric(bbox_heights),
            "area_px2": _summarize_numeric(bbox_areas),
            "relative_area": _summarize_numeric(bbox_rel_areas),
            "aspect_ratio": _summarize_numeric(bbox_aspects),
        },
    }

    # Generate visual plots
    _plot_distributions(
        img_widths=img_widths,
        img_heights=img_heights,
        img_aspects=img_aspects,
        bbox_widths=bbox_widths,
        bbox_heights=bbox_heights,
        bbox_rel_areas=bbox_rel_areas,
        output_path=figures_dir / "dataset_distributions.png",
    )
    _plot_sample_ground_truth(
        sample_records=sample_records,
        output_path=figures_dir / "sample_ground_truth_boxes.png",
        num_samples=9,
    )

    stats_path = reports_dir / "exploration_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    return stats


def _plot_distributions(
    img_widths: list[float],
    img_heights: list[float],
    img_aspects: list[float],
    bbox_widths: list[float],
    bbox_heights: list[float],
    bbox_rel_areas: list[float],
    output_path: Path,
) -> None:
    """Create a 6-panel histogram summary of image and bounding box dimensions."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Car Plate Detection Dataset — Image & Plate Dimension Distributions", fontsize=14, fontweight="bold")

    panels = [
        (axes[0, 0], img_widths, "Image Width (px)", "#2563eb"),
        (axes[0, 1], img_heights, "Image Height (px)", "#0d9488"),
        (axes[0, 2], img_aspects, "Image Aspect Ratio (W/H)", "#7c3aed"),
        (axes[1, 0], bbox_widths, "Plate BBox Width (px)", "#ea580c"),
        (axes[1, 1], bbox_heights, "Plate BBox Height (px)", "#dc2626"),
        (axes[1, 2], [r * 100.0 for r in bbox_rel_areas], "Plate Relative Area (% of image)", "#16a34a"),
    ]

    for ax, data, title, color in panels:
        if data:
            ax.hist(data, bins=25, color=color, alpha=0.82, edgecolor="white")
            ax.axvline(float(np.median(data)), color="black", linestyle="--", linewidth=1.2, label=f"Median: {np.median(data):.2f}")
            ax.legend(fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Count")
        ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_sample_ground_truth(
    sample_records: list[dict[str, Any]],
    output_path: Path,
    num_samples: int = 9,
) -> None:
    """Plot a grid of sample images with their ground truth license plate bounding boxes."""
    if not sample_records:
        return

    rng = np.random.default_rng(42)
    count = min(num_samples, len(sample_records))
    indices = sorted(rng.choice(len(sample_records), size=count, replace=False).tolist())

    cols = 3
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4.5 * rows))
    axes_flat = np.atleast_1d(axes).flatten()
    fig.suptitle("Sample Raw Images with Ground Truth Bounding Boxes", fontsize=14, fontweight="bold")

    for idx, ax in enumerate(axes_flat):
        if idx >= count:
            ax.axis("off")
            continue
        rec = sample_records[indices[idx]]
        img_bgr = cv2.imread(str(rec["img_path"]), cv2.IMREAD_COLOR)
        if img_bgr is None:
            ax.axis("off")
            continue
        vis = img_bgr.copy()
        for box in rec["boxes"]:
            x1, y1, x2, y2 = int(round(box["xmin"])), int(round(box["ymin"])), int(round(box["xmax"])), int(round(box["ymax"]))
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{box['name']} ({x2 - x1}x{y2 - y1})"
            cv2.putText(vis, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        ax.imshow(vis_rgb)
        ax.set_title(f"{rec['stem']} ({rec['width']}x{rec['height']}, {len(rec['boxes'])} box)", fontsize=10)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    result = explore_dataset()
    print(json.dumps(result["counts"], indent=2))
