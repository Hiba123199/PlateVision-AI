"""HOG feature extraction, character quality verification, and .npz dataset builder."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog

from src.preprocessing.image_preprocessing import letterbox_image
from src.segmentation.char_labeler import VALID_CLASSES
from src.utils import load_config, resolve_path, set_seed


def normalize_char_image(image_gray: np.ndarray, target_size: tuple[int, int] = (32, 32)) -> np.ndarray:
    """Normalize a character image to exact target_size (32x32) uint8 grayscale with stretched contrast."""
    if image_gray is None or image_gray.size == 0:
        raise ValueError("Input character image is empty or None.")

    if image_gray.ndim == 3:
        gray = cv2.cvtColor(image_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_gray.copy()

    tw, th = int(target_size[0]), int(target_size[1])
    if gray.shape != (th, tw):
        gray, _ = letterbox_image(gray, target_size=(tw, th), color=(255, 255, 255))

    return cv2.normalize(gray, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX).astype(np.uint8)


def extract_hog_features(
    char_image_32: np.ndarray,
    hog_cfg: dict[str, Any] | None = None,
    visualize: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute a 1D float32 HOG descriptor (and optional visualization) for a 32x32 character."""
    if hog_cfg is None:
        hog_cfg = load_config()["hog"]

    target_size = (int(hog_cfg["image_size"][0]), int(hog_cfg["image_size"][1]))
    norm_img = normalize_char_image(char_image_32, target_size=target_size)
    if hog_cfg.get("tight_ink_crop", False):
        _, ink = cv2.threshold(norm_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        x, y, width, height = cv2.boundingRect(ink)
        if width >= 2 and height >= 4:
            inner_size = (target_size[0] - 4, target_size[1] - 4)
            inner, _ = letterbox_image(norm_img[y:y + height, x:x + width], inner_size, (255, 255, 255))
            norm_img = cv2.copyMakeBorder(inner, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)

    orientations = int(hog_cfg.get("orientations", 9))
    ppc = (int(hog_cfg["pixels_per_cell"][0]), int(hog_cfg["pixels_per_cell"][1]))
    cpb = (int(hog_cfg["cells_per_block"][0]), int(hog_cfg["cells_per_block"][1]))
    block_norm = str(hog_cfg.get("block_norm", "L2-Hys"))
    transform_sqrt = bool(hog_cfg.get("transform_sqrt", True))

    result = hog(
        norm_img,
        orientations=orientations,
        pixels_per_cell=ppc,
        cells_per_block=cpb,
        block_norm=block_norm,
        transform_sqrt=transform_sqrt,
        visualize=visualize,
        feature_vector=True,
    )
    if visualize:
        features, vis_img = result
        return np.asarray(features, dtype=np.float32), np.asarray(vis_img, dtype=np.float32)
    return np.asarray(result, dtype=np.float32)


def augment_char_image(
    char_image_32: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply realistic license-plate character perturbation (rotation, shift, scale, stroke thickness)."""
    h, w = char_image_32.shape[:2]
    angle = float(rng.uniform(-7.0, 7.0))
    scale = float(rng.uniform(0.93, 1.07))
    tx = float(rng.uniform(-1.5, 1.5))
    ty = float(rng.uniform(-1.5, 1.5))
    shear = float(rng.uniform(-0.06, 0.06))

    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    rot_mat[0, 1] += shear
    rot_mat[0, 2] += tx
    rot_mat[1, 2] += ty

    aug = cv2.warpAffine(
        char_image_32,
        rot_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )

    op_choice = int(rng.integers(0, 4))
    if op_choice == 1:
        k = np.ones((2, 2), dtype=np.uint8)
        aug = cv2.erode(aug, k, iterations=1)  # slightly thicker dark ink
    elif op_choice == 2:
        k = np.ones((2, 2), dtype=np.uint8)
        aug = cv2.dilate(aug, k, iterations=1)  # slightly thinner dark ink
    elif op_choice == 3:
        aug = cv2.GaussianBlur(aug, (3, 3), sigmaX=0.55)

    return normalize_char_image(aug, target_size=(w, h))


def audit_and_extract_hog_dataset(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Audit character images & labels, extract HOG matrices X/y for train/val/test, and save .npz."""
    if config is None:
        config = load_config()

    set_seed(int(config["project"]["seed"]))

    chars_root = resolve_path(config["paths"]["characters_dir"])
    figures_dir = resolve_path(config["paths"]["figures_dir"])
    reports_dir = resolve_path(config["paths"]["reports_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    hog_cfg = config["hog"]
    target_w, target_h = int(hog_cfg["image_size"][0]), int(hog_cfg["image_size"][1])

    split_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_hashes: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    quality_issues: list[dict[str, str]] = []
    class_counts_by_split: dict[str, Counter[str]] = {s: Counter() for s in ("train", "val", "test")}

    # Discover all present classes across splits in canonical order
    present_classes_set: set[str] = set()
    for split_name in ("train", "val", "test"):
        split_dir = chars_root / split_name
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing character split directory: {split_dir}")

        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            cls_name = cls_dir.name
            if cls_name not in VALID_CLASSES:
                quality_issues.append(
                    {"split": split_name, "path": str(cls_dir), "issue": f"invalid_class_name:{cls_name}"}
                )
                continue

            pngs = sorted(cls_dir.glob("*.png"))
            if pngs:
                present_classes_set.add(cls_name)

            for img_path in pngs:
                img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img_gray is None or img_gray.size == 0:
                    quality_issues.append(
                        {"split": split_name, "path": str(img_path), "issue": "unreadable_image"}
                    )
                    continue

                if img_gray.shape != (target_h, target_w):
                    quality_issues.append(
                        {
                            "split": split_name,
                            "path": str(img_path),
                            "issue": f"resized_from_{img_gray.shape[1]}x{img_gray.shape[0]}",
                        }
                    )

                if float(np.std(img_gray)) < 2.0:
                    quality_issues.append(
                        {"split": split_name, "path": str(img_path), "issue": "near_constant_blank_image"}
                    )
                    continue

                norm_img = normalize_char_image(img_gray, target_size=(target_w, target_h))
                img_md5 = hashlib.md5(norm_img.tobytes()).hexdigest()
                split_hashes[split_name].add(img_md5)

                feat = extract_hog_features(norm_img, hog_cfg=hog_cfg, visualize=False)
                if not np.all(np.isfinite(feat)) or float(np.linalg.norm(feat)) == 0.0:
                    quality_issues.append(
                        {"split": split_name, "path": str(img_path), "issue": "invalid_or_zero_hog_vector"}
                    )
                    continue

                rel_path = str(img_path.relative_to(resolve_path("."))).replace("\\", "/")
                split_records[split_name].append(
                    {
                        "label_str": cls_name,
                        "path": rel_path,
                        "image_32": norm_img,
                        "feature": feat,
                    }
                )
                class_counts_by_split[split_name][cls_name] += 1

    classes = [c for c in VALID_CLASSES if c in present_classes_set]
    label_to_idx = {c: idx for idx, c in enumerate(classes)}

    # Realistic train-only augmentation for under-represented classes (never touches val or test)
    augment_enabled = bool(hog_cfg.get("augment_train", False))
    min_train_samples = int(hog_cfg.get("min_train_samples_per_class", 40))
    augmented_counts: dict[str, int] = {}
    if augment_enabled:
        rng = np.random.default_rng(int(config["project"]["seed"]))
        train_by_class: dict[str, list[dict[str, Any]]] = {}
        for rec in split_records["train"]:
            train_by_class.setdefault(rec["label_str"], []).append(rec)

        for cls_name in classes:
            cls_recs = train_by_class.get(cls_name, [])
            if 0 < len(cls_recs) < min_train_samples:
                needed = min_train_samples - len(cls_recs)
                for aug_i in range(needed):
                    src_rec = cls_recs[aug_i % len(cls_recs)]
                    aug_img = augment_char_image(src_rec["image_32"], rng)
                    aug_feat = extract_hog_features(aug_img, hog_cfg=hog_cfg, visualize=False)
                    split_records["train"].append(
                        {
                            "label_str": cls_name,
                            "path": f"{src_rec['path']}#aug_{aug_i:02d}",
                            "image_32": aug_img,
                            "feature": aug_feat,
                        }
                    )
                    class_counts_by_split["train"][cls_name] += 1
                augmented_counts[cls_name] = needed

    npz_payload: dict[str, Any] = {
        "classes": np.asarray(classes),
        "hog_params_json": np.asarray(json.dumps(hog_cfg)),
    }

    split_shapes: dict[str, Any] = {}
    feature_dims: set[int] = set()
    all_norms: dict[str, list[float]] = {}

    for split_name in ("train", "val", "test"):
        recs = split_records[split_name]
        if not recs:
            raise RuntimeError(f"No valid characters found in split '{split_name}'.")

        X = np.vstack([r["feature"] for r in recs]).astype(np.float32)
        y_str = np.asarray([r["label_str"] for r in recs])
        y = np.asarray([label_to_idx[lbl] for lbl in y_str], dtype=np.int64)
        paths = np.asarray([r["path"] for r in recs])

        if X.shape[0] != y.shape[0] or X.ndim != 2:
            raise ValueError(f"Shape mismatch in {split_name}: X={X.shape}, y={y.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError(f"Non-finite values found in X_{split_name}")

        feature_dims.add(int(X.shape[1]))
        norms = np.linalg.norm(X, axis=1)
        all_norms[split_name] = norms.tolist()

        npz_payload[f"X_{split_name}"] = X
        npz_payload[f"y_{split_name}"] = y
        npz_payload[f"y_{split_name}_labels"] = y_str
        npz_payload[f"paths_{split_name}"] = paths

        split_shapes[split_name] = {
            "X_shape": list(X.shape),
            "y_shape": list(y.shape),
            "dtype": str(X.dtype),
            "unique_classes": int(len(np.unique(y))),
            "mean_l2_norm": round(float(np.mean(norms)), 4),
            "std_l2_norm": round(float(np.std(norms)), 4),
        }

    if len(feature_dims) != 1:
        raise ValueError(f"Inconsistent HOG feature dimensions across splits: {feature_dims}")
    feature_dim = next(iter(feature_dims))

    out_npz_path = resolve_path(hog_cfg["features_output_npz"])
    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz_path, **npz_payload)

    # Class balance analysis
    train_counts = class_counts_by_split["train"]
    nonzero_train = [train_counts[c] for c in classes if train_counts[c] > 0]
    rare_train_classes = [c for c in classes if train_counts[c] < 5]
    unseen_in_train_but_in_eval = [
        c for c in classes if train_counts[c] == 0 and (class_counts_by_split["val"][c] + class_counts_by_split["test"][c]) > 0
    ]
    eval_classes_missing_in_val = [c for c in classes if class_counts_by_split["val"][c] == 0]
    eval_classes_missing_in_test = [c for c in classes if class_counts_by_split["test"][c] == 0]

    imbalance_ratio = (
        round(float(max(nonzero_train) / min(nonzero_train)), 2) if nonzero_train else 0.0
    )

    # Exact pixel-hash overlap info (note: repeated characters like '1' across different plates may rarely collide,
    # while plate_stem isolation was already verified in Phase 3)
    hash_overlap = {
        "train_vs_val_exact_char_hashes": len(split_hashes["train"] & split_hashes["val"]),
        "train_vs_test_exact_char_hashes": len(split_hashes["train"] & split_hashes["test"]),
        "val_vs_test_exact_char_hashes": len(split_hashes["val"] & split_hashes["test"]),
    }

    # Visualizations
    _plot_hog_descriptors(split_records["train"], hog_cfg, figures_dir / "hog_descriptors_samples.png")
    _plot_hog_dataset_analysis(
        classes=classes,
        class_counts_by_split=class_counts_by_split,
        split_matrices={
            "train": npz_payload["X_train"],
            "val": npz_payload["X_val"],
            "test": npz_payload["X_test"],
        },
        output_path=figures_dir / "hog_dataset_analysis.png",
    )

    summary = {
        "status": "PASSED",
        "features_npz_path": str(hog_cfg["features_output_npz"]),
        "npz_file_size_kb": round(out_npz_path.stat().st_size / 1024.0, 2),
        "hog_parameters": {
            "image_size": [target_w, target_h],
            "orientations": int(hog_cfg.get("orientations", 9)),
            "pixels_per_cell": list(hog_cfg.get("pixels_per_cell", [8, 8])),
            "cells_per_block": list(hog_cfg.get("cells_per_block", [2, 2])),
            "block_norm": str(hog_cfg.get("block_norm", "L2-Hys")),
            "transform_sqrt": bool(hog_cfg.get("transform_sqrt", True)),
        },
        "feature_dimension": feature_dim,
        "num_classes_present": len(classes),
        "classes_present": classes,
        "label_to_idx": label_to_idx,
        "splits": split_shapes,
        "total_samples": sum(s["X_shape"][0] for s in split_shapes.values()),
        "train_augmentation": {
            "enabled": augment_enabled,
            "min_train_samples_per_class": min_train_samples if augment_enabled else None,
            "augmented_samples_added_total": int(sum(augmented_counts.values())),
            "augmented_samples_by_class": augmented_counts,
        },
        "quality_issues_count": len(quality_issues),
        "quality_issues": quality_issues,
        "class_balance": {
            "train_min_count": int(min(nonzero_train)) if nonzero_train else 0,
            "train_median_count": float(np.median(nonzero_train)) if nonzero_train else 0.0,
            "train_max_count": int(max(nonzero_train)) if nonzero_train else 0,
            "train_imbalance_ratio": imbalance_ratio,
            "rare_train_classes_lt_5": rare_train_classes,
            "unseen_in_train_but_in_eval": unseen_in_train_but_in_eval,
            "classes_missing_in_val": eval_classes_missing_in_val,
            "classes_missing_in_test": eval_classes_missing_in_test,
        },
        "exact_char_hash_overlap": hash_overlap,
        "counts_per_class": {
            c: {s: int(class_counts_by_split[s][c]) for s in ("train", "val", "test")}
            for c in classes
        },
    }

    with (reports_dir / "phase4_hog_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def _plot_hog_descriptors(
    train_records: list[dict[str, Any]],
    hog_cfg: dict[str, Any],
    output_path: Path,
    num_samples: int = 12,
) -> None:
    """Visualize 32x32 normalized characters, HOG gradient images, and feature vector profiles."""
    if not train_records:
        return

    # Pick diverse classes (mix of digits & letters)
    by_class: dict[str, dict[str, Any]] = {}
    for rec in train_records:
        by_class.setdefault(rec["label_str"], rec)

    preferred = ["0", "1", "2", "5", "8", "9", "A", "B", "E", "H", "M", "R", "K", "P"]
    chosen: list[dict[str, Any]] = []
    for cls in preferred:
        if cls in by_class and len(chosen) < num_samples:
            chosen.append(by_class[cls])
    for cls, rec in sorted(by_class.items()):
        if len(chosen) >= num_samples:
            break
        if all(c["label_str"] != cls for c in chosen):
            chosen.append(rec)

    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols * 2, figsize=(16, 2.7 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    ori = int(hog_cfg.get("orientations", 9))
    ppc = hog_cfg.get("pixels_per_cell", [8, 8])
    cpb = hog_cfg.get("cells_per_block", [2, 2])
    fig.suptitle(
        f"Phase 4 — Descripteurs HOG (32×32, {ori} orientations, cellules {ppc[0]}×{ppc[1]}, blocs {cpb[0]}×{cpb[1]})",
        fontsize=14,
        fontweight="bold",
    )

    for idx, rec in enumerate(chosen):
        r = idx // cols
        c_pair = (idx % cols) * 2
        feat, hog_vis = extract_hog_features(rec["image_32"], hog_cfg=hog_cfg, visualize=True)

        ax_img = axes[r, c_pair]
        ax_hog = axes[r, c_pair + 1]

        ax_img.imshow(rec["image_32"], cmap="gray", vmin=0, vmax=255)
        ax_img.set_title(f"Char '{rec['label_str']}' (32×32)", fontsize=9.5, fontweight="bold")
        ax_img.set_xticks([])
        ax_img.set_yticks([])

        ax_hog.imshow(hog_vis, cmap="inferno")
        ax_hog.set_title(f"HOG (dim={len(feat)})", fontsize=9.5)
        ax_hog.set_xticks([])
        ax_hog.set_yticks([])

    # Turn off any unused subplots
    for idx in range(len(chosen), rows * cols):
        r = idx // cols
        c_pair = (idx % cols) * 2
        axes[r, c_pair].axis("off")
        axes[r, c_pair + 1].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_hog_dataset_analysis(
    classes: list[str],
    class_counts_by_split: dict[str, Counter[str]],
    split_matrices: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Plot class balance across splits and mean HOG descriptor profiles across splits."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw={"width_ratios": [2.6, 1.5]})
    fig.suptitle("Phase 4 — Équilibre des Classes et Cohérence des Vecteurs HOG", fontsize=14, fontweight="bold")

    x = np.arange(len(classes))
    tr = np.array([class_counts_by_split["train"][c] for c in classes])
    va = np.array([class_counts_by_split["val"][c] for c in classes])
    te = np.array([class_counts_by_split["test"][c] for c in classes])

    ax1.bar(x, tr, label="Train", color="#2563eb")
    ax1.bar(x, va, bottom=tr, label="Val", color="#f59e0b")
    ax1.bar(x, te, bottom=tr + va, label="Test", color="#10b981")
    ax1.axhline(5, color="#dc2626", linestyle="--", linewidth=1.2, label="Seuil min recommandé (5)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(classes, fontsize=9)
    ax1.set_ylabel("Échantillons")
    ax1.set_title("Effectifs par classe présente et par ensemble")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend()

    n_dims = split_matrices["train"].shape[1]
    dims = np.arange(n_dims)
    for sname, color in [("train", "#2563eb"), ("val", "#f59e0b"), ("test", "#10b981")]:
        mean_vec = np.mean(split_matrices[sname], axis=0)
        ax2.plot(dims, mean_vec, label=f"{sname.capitalize()} (n={len(split_matrices[sname])})", color=color, alpha=0.85, linewidth=1.2)
    ax2.set_title(f"Profil moyen des {n_dims} descripteurs HOG")
    ax2.set_xlabel(f"Indice de composante HOG (0–{n_dims - 1})")
    ax2.set_ylabel("Magnitude moyenne")
    ax2.grid(alpha=0.25)
    ax2.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
