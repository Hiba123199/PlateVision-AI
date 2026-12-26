"""OpenCV license plate preprocessing, contour-based character segmentation, and 32x32 normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from src.preprocessing.image_preprocessing import letterbox_image
from src.segmentation.plate_artifacts import partition_character_boxes
from src.utils import load_config


@dataclass
class PlateSegmentationResult:
    """Outputs and intermediate OpenCV artifacts for a segmented license plate."""

    normalized_bgr: np.ndarray
    gray: np.ndarray
    denoised: np.ndarray
    binary: np.ndarray
    morphed: np.ndarray
    polarity: str
    method: str
    char_bboxes: list[list[int]]  # [x, y, w, h] sorted in reading order
    char_images_32: list[np.ndarray]  # 32x32 grayscale (dark ink on white bg)
    segmentation_stage: str = "primary"
    discarded_bboxes: list[tuple[list[int], str]] = field(default_factory=list)


def _normalize_plate_size(plate_bgr: np.ndarray, target_height: int = 96) -> np.ndarray:
    """Resize plate crop to a uniform height using Lanczos/Cubic interpolation for low-res plates."""
    h, w = plate_bgr.shape[:2]
    if h == target_height:
        return plate_bgr.copy()
    scale = target_height / float(h)
    new_w = max(1, int(round(w * scale)))
    if scale > 1.5:
        interp = cv2.INTER_LANCZOS4
    elif scale > 1.0:
        interp = cv2.INTER_CUBIC
    else:
        interp = cv2.INTER_AREA
    return cv2.resize(plate_bgr, (new_w, target_height), interpolation=interp)


def _enhance_contrast_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid: tuple[int, int] = (8, 4),
) -> np.ndarray:
    """Apply CLAHE local contrast enhancement for low-contrast or uneven-lighting plates."""
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid[0]), int(tile_grid[1])))
    return clahe.apply(gray)


def _denoise_gray(gray: np.ndarray, method: str = "gaussian", kernel_size: int = 3) -> np.ndarray:
    """Apply configurable OpenCV noise reduction to a grayscale plate."""
    k = max(3, int(kernel_size) | 1)
    m = method.lower()
    if m == "median":
        return cv2.medianBlur(gray, k)
    if m == "bilateral":
        return cv2.bilateralFilter(gray, d=5, sigmaColor=40, sigmaSpace=40)
    return cv2.GaussianBlur(gray, (k, k), 0)


def _suppress_border_frame(binary: np.ndarray, margin_px: int = 1) -> np.ndarray:
    """Remove image-edge pixels and long frame rules near the plate perimeter."""
    out = binary.copy()
    h, w = out.shape[:2]
    if margin_px > 0 and h > 2 * margin_px and w > 2 * margin_px:
        out[:margin_px, :] = 0
        out[-margin_px:, :] = 0
        out[:, :margin_px] = 0
        out[:, -margin_px:] = 0

    if h < 12 or w < 24:
        return out

    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, h // 2)))
    vertical_rules = cv2.morphologyEx(out, cv2.MORPH_OPEN, vertical_kernel)
    edge_y = max(2, int(round(h * 0.16)))
    out[:edge_y, :] = 0
    out[-edge_y:, :] = 0

    edge_x = max(2, int(round(w * 0.06)))
    out[:, :edge_x] = cv2.subtract(out[:, :edge_x], vertical_rules[:, :edge_x])
    out[:, -edge_x:] = cv2.subtract(out[:, -edge_x:], vertical_rules[:, -edge_x:])
    return out


def _split_wide_character_component(
    morphed: np.ndarray,
    bbox: list[int],
    min_width: int,
    min_aspect_ratio: float,
    max_aspect_ratio: float,
    min_fill_ratio: float,
    max_fill_ratio: float,
    max_width_ratio: float,
) -> list[list[int]]:
    """Split a wide connected component only when its center projection has a strong valley."""
    x, y, w, h = bbox
    if h <= 0 or w / float(h) <= max_aspect_ratio * 1.05:
        return []

    roi = morphed[y : y + h, x : x + w]
    projection = np.count_nonzero(roi, axis=0).astype(np.float32)
    if projection.size < 3 or float(projection.max()) == 0.0:
        return []

    smoothed = np.convolve(projection, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    search_start = max(1, int(round(w * 0.35)))
    search_end = min(w - 1, int(round(w * 0.65)) + 1)
    if search_start >= search_end:
        return []

    split_at = search_start + int(np.argmin(smoothed[search_start:search_end]))
    if smoothed[split_at] > 0.25 * float(smoothed.max()):
        return []

    split_boxes: list[list[int]] = []
    for left, right in ((0, split_at), (split_at, w)):
        part_w = right - left
        aspect_ratio = part_w / float(h)
        if part_w < min_width or not (min_aspect_ratio <= aspect_ratio <= max_aspect_ratio):
            return []
        if part_w / float(morphed.shape[1]) > max_width_ratio:
            return []
        part = roi[:, left:right]
        fill_ratio = float(np.count_nonzero(part)) / float(part_w * h)
        if not (min_fill_ratio <= fill_ratio <= max_fill_ratio):
            return []
        split_boxes.append([x + left, y, part_w, h])
    return split_boxes


def _box_iou_xywh(a: list[int], b: list[int]) -> float:
    """Compute IoU between two [x, y, w, h] boxes."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _deduplicate_boxes(boxes: list[list[int]], iou_thresh: float = 0.55) -> list[list[int]]:
    """Remove nested or strongly overlapping contour boxes, keeping the larger outer box."""
    if len(boxes) <= 1:
        return boxes
    ordered = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept: list[list[int]] = []
    for box in ordered:
        bx1, by1, bw, bh = box
        bx2, by2 = bx1 + bw, by1 + bh
        area_b = bw * bh
        is_dup = False
        for k in kept:
            kx1, ky1, kw, kh = k
            kx2, ky2 = kx1 + kw, ky1 + kh
            ix1, iy1 = max(bx1, kx1), max(by1, ky1)
            ix2, iy2 = min(bx2, kx2), min(by2, ky2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if _box_iou_xywh(box, k) > iou_thresh or (area_b > 0 and inter / area_b > 0.75):
                is_dup = True
                break
        if not is_dup:
            kept.append(box)
    return kept


def filter_character_contours(
    morphed: np.ndarray,
    plate_shape: tuple[int, int],
    filters_cfg: dict[str, Any],
) -> list[list[int]]:
    """Extract and filter character bounding boxes [x, y, w, h] by size, aspect ratio, fill, and position."""
    plate_h, plate_w = plate_shape
    contours, _ = cv2.findContours(morphed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_h_ratio = float(filters_cfg.get("min_height_ratio", 0.22))
    max_h_ratio = float(filters_cfg.get("max_height_ratio", 0.92))
    min_ar = float(filters_cfg.get("min_aspect_ratio", 0.12))
    max_ar = float(filters_cfg.get("max_aspect_ratio", 1.15))
    min_w = int(filters_cfg.get("min_width_px", 4))
    min_h = int(filters_cfg.get("min_height_px", 14))
    min_fill = float(filters_cfg.get("min_fill_ratio", 0.12))
    max_fill = float(filters_cfg.get("max_fill_ratio", 0.95))
    max_w_ratio = float(filters_cfg.get("max_width_ratio", 0.35))

    candidates: list[list[int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < min_w or h < min_h:
            continue

        h_ratio = h / float(plate_h)
        w_ratio = w / float(plate_w)
        ar = w / float(h)
        if not (min_h_ratio <= h_ratio <= max_h_ratio):
            continue
        if ar > max_ar:
            if w_ratio <= max_w_ratio * 2.0:
                candidates.extend(
                    _split_wide_character_component(
                        morphed,
                        [int(x), int(y), int(w), int(h)],
                        min_width=min_w,
                        min_aspect_ratio=min_ar,
                        max_aspect_ratio=max_ar,
                        min_fill_ratio=min_fill,
                        max_fill_ratio=max_fill,
                        max_width_ratio=max_w_ratio,
                    )
                )
            continue
        if w_ratio > max_w_ratio or ar < min_ar:
            continue

        roi = morphed[y : y + h, x : x + w]
        fill_ratio = float(np.count_nonzero(roi)) / float(w * h)
        if not (min_fill <= fill_ratio <= max_fill):
            continue

        # Reject thin horizontal/vertical artifacts glued strictly along top/bottom frame edges
        if y == 0 and h_ratio < 0.28:
            continue
        if (y + h) >= plate_h and h_ratio < 0.28:
            continue

        candidates.append([int(x), int(y), int(w), int(h)])

    return _deduplicate_boxes(candidates)


def sort_bboxes_reading_order(
    bboxes: list[list[int]],
    row_cluster_factor: float = 0.45,
) -> list[list[int]]:
    """Sort character bounding boxes [x, y, w, h] in reading order (supports 1-line & 2-line plates)."""
    if len(bboxes) <= 1:
        return list(bboxes)

    median_h = float(np.median([b[3] for b in bboxes]))
    y_sorted = sorted(bboxes, key=lambda b: b[1] + b[3] / 2.0)

    rows: list[list[list[int]]] = []
    row_means: list[float] = []

    for box in y_sorted:
        yc = box[1] + box[3] / 2.0
        if not rows:
            rows.append([box])
            row_means.append(yc)
            continue
        if abs(yc - row_means[-1]) <= row_cluster_factor * median_h:
            rows[-1].append(box)
            row_means[-1] = float(np.mean([b[1] + b[3] / 2.0 for b in rows[-1]]))
        else:
            rows.append([box])
            row_means.append(yc)

    row_order = sorted(range(len(rows)), key=lambda idx: row_means[idx])
    ordered: list[list[int]] = []
    for r_idx in row_order:
        row_sorted = sorted(rows[r_idx], key=lambda b: b[0])
        ordered.extend(row_sorted)
    return ordered


def resize_char_32x32(
    gray_plate: np.ndarray,
    bbox_xywh: list[int],
    polarity: str,
    target_size: tuple[int, int] = (32, 32),
    pad_color: int = 255,
    inner_margin: int = 2,
) -> np.ndarray:
    """Crop a character ROI, normalize polarity to dark-on-light, and resize to 32x32 keeping aspect ratio."""
    x, y, w, h = bbox_xywh
    roi = gray_plate[y : y + h, x : x + w].copy()

    # Standardize all saved characters to dark ink on bright background
    if polarity == "light_on_dark":
        roi = 255 - roi

    # Stretch local contrast cleanly into [0, 255]
    roi = cv2.normalize(roi, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    tw, th = int(target_size[0]), int(target_size[1])
    inner_w = max(4, tw - 2 * inner_margin)
    inner_h = max(4, th - 2 * inner_margin)

    inner_img, _ = letterbox_image(roi, target_size=(inner_w, inner_h), color=(pad_color, pad_color, pad_color))
    if inner_margin > 0:
        out = cv2.copyMakeBorder(
            inner_img,
            inner_margin,
            th - inner_h - inner_margin,
            inner_margin,
            tw - inner_w - inner_margin,
            borderType=cv2.BORDER_CONSTANT,
            value=int(pad_color),
        )
    else:
        out = inner_img
    return out


def _score_candidate_boxes(boxes: list[list[int]]) -> float:
    """Score a candidate segmentation hypothesis (prefers 3-10 consistent-height aligned boxes)."""
    n = len(boxes)
    if n == 0:
        return -10.0

    heights = np.asarray([b[3] for b in boxes], dtype=np.float64)
    mean_h = float(np.mean(heights))
    cv_h = float(np.std(heights) / mean_h) if mean_h > 0 else 1.0
    consistency = 1.0 / (1.0 + 3.0 * cv_h)

    if 3 <= n <= 10:
        count_score = float(n)
    elif n < 3:
        count_score = float(n) * 0.6
    else:
        count_score = max(1.0, 10.0 - 0.8 * (n - 10))

    return count_score * (0.5 + 0.5 * consistency)


def _remove_plate_rules(binary: np.ndarray) -> np.ndarray:
    """Remove long rules near the edges while preserving letters close to them."""
    h, w = binary.shape
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, w // 3), 1))
    vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, 3 * h // 4)))
    rules_h = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal)
    rules_v = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical)
    cleaned = binary.copy()
    edge_y, edge_x = max(1, h // 5), max(1, w // 9)
    cleaned[:edge_y] = cv2.subtract(cleaned[:edge_y], rules_h[:edge_y])
    cleaned[-edge_y:] = cv2.subtract(cleaned[-edge_y:], rules_h[-edge_y:])
    cleaned[:, :edge_x] = cv2.subtract(cleaned[:, :edge_x], rules_v[:, :edge_x])
    cleaned[:, -edge_x:] = cv2.subtract(cleaned[:, -edge_x:], rules_v[:, -edge_x:])
    cleaned[[0, -1], :] = 0
    cleaned[:, [0, -1]] = 0
    return cleaned


def _split_touching_boxes(
    binary: np.ndarray, boxes: list[list[int]], typical_aspect: float
) -> list[list[int]]:
    """Cut at a low-ink column when both halves have the height of a glyph."""
    result = []
    for x, y, w, h in boxes:
        if w / h >= max(0.86, 1.55 * typical_aspect):
            roi = binary[y : y + h, x : x + w]
            ink = np.count_nonzero(roi, axis=0)
            left, right = int(0.28 * w), int(0.72 * w)
            cut = left + int(np.argmin(ink[left:right] + 0.25 * np.abs(np.arange(left, right) - w / 2)))
            if ink[cut] <= 0.27 * h:
                pieces = [cv2.boundingRect(part) for part in (roi[:, :cut], roi[:, cut:])]
                if all(ph >= 0.75 * h and pw >= 0.16 * h for _, _, pw, ph in pieces):
                    for offset, (px, py, pw, ph) in zip((0, cut), pieces):
                        result.append([x + offset + px, y + py, pw, ph])
                    continue
        result.append([x, y, w, h])
    return result


def _coherent_character_rows(
    binary: np.ndarray, boxes: list[list[int]]
) -> tuple[float, list[list[int]]]:
    """Keep rows of comparable glyph heights with centers along a plausible baseline."""
    if len(boxes) < 2:
        return 0.25 * len(boxes), boxes

    boxes_array = np.asarray(boxes, dtype=float)
    x, y, widths, heights = boxes_array.T
    cx, cy = x + widths / 2, y + heights / 2
    plate_h, plate_w = binary.shape
    candidates: dict[tuple[int, ...], float] = {}
    for i, height in enumerate(heights):
        comparable = (heights >= 0.60 * height) & (heights <= 1.55 * height)
        for slope in (0, -0.30, -0.20, -0.10, 0.10, 0.20, 0.30):
            residual = np.abs(cy - cy[i] - slope * (cx - cx[i]))
            indices = tuple(np.flatnonzero(comparable & (residual <= 0.28 * height)))
            if len(indices) < 2:
                continue
            idx = list(indices)
            row_h = float(np.median(heights[idx]))
            spread = float(np.ptp(cx[idx])) / plate_w
            variation = float(np.std(heights[idx]) / row_h)
            alignment = float(np.mean(residual[idx]) / row_h)
            count = len(idx)
            score = (
                min(count, 8) ** 0.68 * (row_h / plate_h) ** 0.55
                + 0.45 * min(spread, 0.8) - 0.8 * variation - 0.65 * alignment
                - 0.25 * max(0, count - 9)
            )
            candidates[indices] = max(score, candidates.get(indices, 0.0))
    if not candidates:
        return 0.3, [boxes[int(np.argmax(heights))]]

    main = max(candidates, key=candidates.__getitem__)
    score = candidates[main]
    main_height = np.median(heights[list(main)])
    second = [
        row for row in candidates
        if not set(row).intersection(main)
        and 0.64 * main_height <= np.median(heights[list(row)]) <= 1.5 * main_height
        and abs(np.median(cy[list(main)]) - np.median(cy[list(row)])) >= 0.72 * main_height
    ]
    rows = [main]
    if second and plate_w / plate_h < 3.3:
        other = max(second, key=candidates.__getitem__)
        rows.append(other)
        score += 0.75 * candidates[other]
    ordered = []
    for row in sorted(rows, key=lambda group: np.median(cy[list(group)])):
        row_boxes = [boxes[i] for i in row]
        aspects = [w / h for _, _, w, h in row_boxes if 0.26 <= w / h <= 0.78]
        typical_aspect = float(np.median(aspects)) if aspects else 0.55
        ordered.extend(sorted(_split_touching_boxes(binary, row_boxes, typical_aspect),
                              key=lambda box: box[0]))
    return score, ordered


def _fallback_trimmed_erosion(
    denoised: np.ndarray,
    filters_cfg: dict[str, Any],
) -> tuple[str, str, np.ndarray, np.ndarray, list[list[int]]] | None:
    """Fallback 1: trim outer plate frame, enhance stroke contrast, and split touching chars via erosion."""
    h, w = denoised.shape[:2]
    pad_y = max(2, int(round(h * 0.06)))
    pad_x = max(2, int(round(w * 0.04)))
    if h <= 2 * pad_y + 8 or w <= 2 * pad_x + 8:
        return None

    k_hat = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, h // 4), max(9, h // 4)))
    blackhat = cv2.morphologyEx(denoised, cv2.MORPH_BLACKHAT, k_hat)
    tophat = cv2.morphologyEx(denoised, cv2.MORPH_TOPHAT, k_hat)

    _, bh_otsu = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, th_otsu = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adap_fine = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 13, 6)
    adap_fine_inv = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 13, -6)

    k_erode_h = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1))
    candidates = [
        ("dark_on_light", "fallback_blackhat", bh_otsu),
        ("dark_on_light", "fallback_adap13", adap_fine),
        ("light_on_dark", "fallback_tophat", th_otsu),
        ("light_on_dark", "fallback_adap13_inv", adap_fine_inv),
    ]

    best_score = -1e9
    best_res: tuple[str, str, np.ndarray, np.ndarray, list[list[int]]] | None = None
    for polarity, method, bin_img in candidates:
        trimmed = bin_img.copy()
        trimmed[:pad_y, :] = 0
        trimmed[-pad_y:, :] = 0
        trimmed[:, :pad_x] = 0
        trimmed[:, -pad_x:] = 0

        eroded = cv2.erode(trimmed, k_erode_h, iterations=1)
        boxes = filter_character_contours(eroded, denoised.shape[:2], filters_cfg)
        if len(boxes) >= 2:
            sc = _score_candidate_boxes(boxes)
            if sc > best_score:
                best_score = sc
                best_res = (polarity, method, trimmed, eroded, boxes)
    return best_res


def _fallback_vertical_projection(
    morphed: np.ndarray,
    filters_cfg: dict[str, Any],
) -> list[list[int]]:
    """Fallback 2: slice characters using vertical ink projection valleys when contours fail."""
    h, w = morphed.shape[:2]
    row_density = np.mean(morphed > 0, axis=1)
    active_rows = np.where(row_density > 0.08)[0]
    if len(active_rows) < 8:
        return []

    y1 = int(active_rows[0])
    y2 = int(active_rows[-1]) + 1
    band_h = y2 - y1
    if band_h < int(filters_cfg.get("min_height_px", 14)):
        return []

    col_sum = np.sum(morphed[y1:y2, :] > 0, axis=0).astype(np.float32)
    threshold = max(1.0, 0.12 * band_h)
    active_cols = col_sum >= threshold

    # Extract contiguous x-segments
    segments: list[tuple[int, int]] = []
    in_seg = False
    start = 0
    for x in range(w):
        if active_cols[x] and not in_seg:
            in_seg = True
            start = x
        elif not active_cols[x] and in_seg:
            in_seg = False
            segments.append((start, x))
    if in_seg:
        segments.append((start, w))

    # Split overly wide merged segments at projection local minima
    boxes: list[list[int]] = []
    min_w = int(filters_cfg.get("min_width_px", 4))
    max_char_w = int(round(band_h * 1.10))
    for sx, ex in segments:
        seg_w = ex - sx
        if seg_w < min_w:
            continue
        if seg_w <= max_char_w:
            boxes.append([sx, y1, seg_w, band_h])
        else:
            # Estimate character count and split at minimum ink columns near expected boundaries
            n_est = max(2, int(round(seg_w / max(8.0, band_h * 0.58))))
            step = seg_w / n_est
            cuts = [sx]
            for k in range(1, n_est):
                center = int(round(sx + k * step))
                lo = max(cuts[-1] + min_w, center - max(3, int(step * 0.25)))
                hi = min(ex - min_w, center + max(3, int(step * 0.25)))
                if lo < hi:
                    split_x = lo + int(np.argmin(col_sum[lo:hi]))
                    cuts.append(split_x)
            cuts.append(ex)
            for a, b in zip(cuts[:-1], cuts[1:]):
                if (b - a) >= min_w and (b - a) <= max_char_w * 1.2:
                    boxes.append([int(a), int(y1), int(b - a), int(band_h)])

    return boxes if len(boxes) >= 2 else []


def segment_plate(
    plate_bgr: np.ndarray,
    config: dict[str, Any] | None = None,
) -> PlateSegmentationResult:
    """Preprocess a plate crop with OpenCV (interpolation, CLAHE, adaptive) and segment sorted 32x32 chars."""
    if plate_bgr is None or plate_bgr.size == 0:
        raise ValueError("Input plate image is empty or None.")

    if config is None:
        config = load_config()
    seg_cfg = config["segmentation"]
    coherent_rows = seg_cfg.get("method_profile", "legacy") == "coherent_rows"

    norm_h = int(seg_cfg.get("normalized_plate_height", 96))
    norm_bgr = _normalize_plate_size(plate_bgr, target_height=norm_h)
    gray = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY)

    enhanced = (
        _enhance_contrast_clahe(
            gray,
            clip_limit=float(seg_cfg.get("clahe_clip_limit", 2.5)),
            tile_grid=tuple(int(v) for v in seg_cfg.get("clahe_tile_grid", [8, 4])),
        )
        if bool(seg_cfg.get("apply_clahe", True))
        else gray.copy()
    )

    denoised = _denoise_gray(
        enhanced,
        method=str(seg_cfg.get("denoise_method", "gaussian")),
        kernel_size=int(seg_cfg.get("denoise_kernel", 3)),
    )
    if coherent_rows and plate_bgr.shape[0] <= 25:
        denoised = cv2.addWeighted(gray, 0.55, denoised, 0.45, 0)

    block_size = max(3, int(seg_cfg.get("adaptive_block_size", 19)) | 1)
    c_val = int(seg_cfg.get("adaptive_c", 5))
    fine_block = max(3, int(seg_cfg.get("adaptive_fine_block_size", 15)) | 1)
    fine_c = int(seg_cfg.get("adaptive_fine_c", 8))

    open_k = tuple(int(v) for v in seg_cfg.get("morph_open_kernel", [2, 2]))
    close_k = tuple(int(v) for v in seg_cfg.get("morph_close_kernel", [2, 2]))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, open_k)
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, close_k)
    margin = int(seg_cfg["char_filters"].get("border_margin_px", 1))

    # Primary hypotheses: multi-polarity Otsu & dual-scale Adaptive Gaussian
    _, otsu_inv = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, otsu_norm = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adap_inv = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, c_val
    )
    adap_norm = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, -c_val
    )
    adap_fine_inv = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, fine_block, fine_c
    )
    adap_fine_norm = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, fine_block, -fine_c
    )

    hypotheses = [
        ("dark_on_light", "otsu", otsu_inv),
        ("dark_on_light", "adaptive", adap_inv),
        ("dark_on_light", "adaptive_fine", adap_fine_inv),
        ("light_on_dark", "otsu", otsu_norm),
        ("light_on_dark", "adaptive", adap_norm),
        ("light_on_dark", "adaptive_fine", adap_fine_norm),
    ]

    best_score = -1e9
    best_data: tuple[str, str, np.ndarray, np.ndarray, list[list[int]]] | None = None

    for polarity, method, binary_raw in hypotheses:
        if coherent_rows:
            binary_clean = _remove_plate_rules(binary_raw)
            filters = {**seg_cfg["char_filters"], "min_height_ratio": 0.19,
                       "max_height_ratio": 0.96, "max_aspect_ratio": 1.65,
                       "max_width_ratio": 0.52, "min_aspect_ratio": 0.09,
                       "max_fill_ratio": 0.98}
            # Opening removes narrow bridges without closing the spaces between glyphs.
            opened = cv2.morphologyEx(binary_clean, cv2.MORPH_OPEN, k_open)
            for suffix, mask in (("", binary_clean), ("_opened", opened)):
                boxes = filter_character_contours(mask, gray.shape, filters)
                score, boxes = _coherent_character_rows(mask, boxes)
                if score > best_score:
                    best_score = score
                    best_data = (polarity, method + suffix, binary_clean, mask, boxes)
            continue
        binary_clean = _suppress_border_frame(binary_raw, margin_px=margin)
        morphed = cv2.morphologyEx(binary_clean, cv2.MORPH_OPEN, k_open, iterations=1)
        morphed = cv2.morphologyEx(morphed, cv2.MORPH_CLOSE, k_close, iterations=1)
        boxes = filter_character_contours(morphed, gray.shape[:2], seg_cfg["char_filters"])
        score = _score_candidate_boxes(boxes)
        if score > best_score:
            best_score = score
            best_data = (polarity, method, binary_clean, morphed, boxes)

    assert best_data is not None
    polarity, method, binary_best, morphed_best, boxes_best = best_data
    segmentation_stage = "primary"

    # Alternative fallback segmentation when primary yields fewer than 2 characters
    if not coherent_rows and len(boxes_best) < 2 and bool(seg_cfg.get("enable_fallback", True)):
        fb1 = _fallback_trimmed_erosion(denoised, seg_cfg["char_filters"])
        if fb1 is not None and len(fb1[4]) >= 2:
            polarity, method, binary_best, morphed_best, boxes_best = fb1
            segmentation_stage = "fallback_trimmed_erosion"
        else:
            proj_boxes = _fallback_vertical_projection(morphed_best, seg_cfg["char_filters"])
            if len(proj_boxes) >= 2:
                boxes_best = proj_boxes
                segmentation_stage = "fallback_projection"

    sorted_boxes = boxes_best if coherent_rows else sort_bboxes_reading_order(
        boxes_best,
        row_cluster_factor=float(seg_cfg["char_filters"].get("row_cluster_factor", 0.45)),
    )
    discarded = []
    if seg_cfg.get("filter_plate_artifacts", False):
        sorted_boxes, discarded = partition_character_boxes(norm_bgr, morphed_best, sorted_boxes)

    target_size = (
        int(seg_cfg["char_target_size"][0]),
        int(seg_cfg["char_target_size"][1]),
    )
    pad_color = int(seg_cfg.get("char_pad_color", 255))

    char_crops = [
        resize_char_32x32(
            gray,
            box,
            polarity=polarity,
            target_size=target_size,
            pad_color=pad_color,
        )
        for box in sorted_boxes
    ]

    return PlateSegmentationResult(
        normalized_bgr=norm_bgr,
        gray=gray,
        denoised=denoised,
        binary=binary_best,
        morphed=morphed_best,
        polarity=polarity,
        method=method,
        char_bboxes=sorted_boxes,
        char_images_32=char_crops,
        segmentation_stage=segmentation_stage,
        discarded_bboxes=discarded,
    )
