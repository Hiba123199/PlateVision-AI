"""Optional train-calibrated rejection and repair of split glyphs."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from src.recognition.hog_features import extract_hog_features
from src.segmentation.char_segmenter import PlateSegmentationResult, resize_char_32x32


@dataclass(frozen=True)
class GlyphPrediction:
    char: str
    score: float
    distance_ratio: float = 0.0


def predict_glyphs(glyphs, model, classes, hog, policy=None):
    if not glyphs:
        return []
    vectors = np.stack([extract_hog_features(image, hog_cfg=hog) for image in glyphs])
    indices = model.predict(vectors)
    scores = model.predict_proba(vectors).max(axis=1) if hasattr(model, "predict_proba") else np.ones(len(indices))
    chars = [classes[int(index)] for index in indices]
    ratios = np.zeros(len(indices))
    if policy is not None:
        knn = model.named_steps["knn"]
        distances, neighbors = knn.kneighbors(model[:-1].transform(vectors))
        neighbor_labels = np.asarray(policy["training_labels"])[neighbors]
        for i, (label, char) in enumerate(zip(indices, chars, strict=True)):
            closest = np.min(distances[i][neighbor_labels[i] == label], initial=np.inf)
            ratios[i] = closest / policy["distance_limits"][char]
    return [GlyphPrediction(char, float(score), float(ratio))
            for char, score, ratio in zip(chars, scores, ratios, strict=True)]


def _split_union(left: list[int], right: list[int]) -> list[int] | None:
    x, y, w, h = left
    rx, ry, rw, rh = right
    height = min(h, rh)
    overlap = min(y + h, ry + rh) - max(y, ry)
    gap = rx - x - w
    if overlap < 0.78 * height or max(h, rh) > 1.28 * height or not -1 <= gap <= 0.24 * height:
        return None
    outer_width = rx + rw - x
    if max(w, rw) > 0.40 * height or not 0.38 * height <= outer_width <= 1.15 * height:
        return None
    top = min(y, ry)
    return [x, top, outer_width, max(y + h, ry + rh) - top]


def _ink_connects(seg: PlateSegmentationResult, box: list[int], left_width: int, right_start: int) -> bool:
    x, y, w, h = box
    margin = max(1, int(0.15 * h))
    interior = seg.gray[y + margin:y + h - margin, x:x + w]
    threshold = cv2.THRESH_BINARY_INV if seg.polarity == "dark_on_light" else cv2.THRESH_BINARY
    _, ink = cv2.threshold(interior, 0, 255, threshold | cv2.THRESH_OTSU)
    _, components = cv2.connectedComponents(ink, connectivity=8)
    left = set(np.unique(components[:, :left_width])) - {0}
    right = set(np.unique(components[:, right_start:])) - {0}
    return bool(left & right)


def center_stroke_direction(glyph: np.ndarray) -> float | None:
    """Measure whether the inner strokes rise or descend toward the centre."""
    _, ink = cv2.threshold(glyph, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    x, y, w, h = cv2.boundingRect(ink)
    if min(w, h) < 7:
        return None
    axis, levels = [], []
    for col in range(round(0.23 * w), round(0.78 * w)):
        rows = np.flatnonzero(ink[y:y + h, x + col])
        if rows.size:
            axis.append(abs((col + 0.5) / w - 0.5))
            levels.append(float(np.mean(rows)) / h)
    if len(axis) < 5 or np.std(levels) < 1e-6:
        return None
    return float(np.corrcoef(axis, levels)[0, 1])


def _check_joined_shape(glyph, vote, model, classes, hog, policy):
    thresholds = policy.get("repair_shape_thresholds")
    if not thresholds or vote.char not in "MW":
        return vote
    direction = center_stroke_direction(glyph)
    if direction is None:
        return vote
    if vote.char == "W" and direction <= thresholds["M"]:
        alternative = "M"
    elif vote.char == "M" and direction >= thresholds["W"]:
        alternative = "W"
    else:
        return vote
    features = extract_hog_features(glyph, hog_cfg=hog)[None, :]
    knn = model.named_steps["knn"]
    distances, indices = knn.kneighbors(model[:-1].transform(features), n_neighbors=knn.n_samples_fit_)
    labels = np.asarray(policy["training_labels"])[indices[0]]
    distance = np.min(distances[0][labels == classes.index(alternative)], initial=np.inf)
    ratio = distance / policy["distance_limits"][alternative]
    # An alternative may have a valid train distance even if the unrestricted K-NN gave it no vote.
    return GlyphPrediction(alternative, 0.0, float(ratio)) if ratio <= 0.95 else vote


def _artifact_geometry(seg: PlateSegmentationResult, box: list[int], boxes: list[list[int]]) -> str | None:
    x, y, w, h = box
    height, width = seg.gray.shape
    center = y + h / 2
    aligned = []
    for other in boxes:
        _, py, pw, ph = other
        if (other is not box and ph >= 0.22 * height and 0.16 <= pw / ph <= 1.3
                and abs(center - py - ph / 2) <= 0.39 * ph):
            aligned.append(ph)
    if len(aligned) >= 2:
        row_height = np.median(aligned)
        if h < 0.72 * row_height and w < 0.92 * row_height:
            return "petit contour dans la ligne"
    if min(x, width - x - w) <= 0.06 * width and w <= 0.55 * h:
        hsv = cv2.cvtColor(seg.normalized_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
        center_band = seg.normalized_bgr[:, width // 3: 2 * width // 3]
        if hsv.size and center_band.size:
            saturation = cv2.cvtColor(center_band, cv2.COLOR_BGR2HSV)[:, :, 1]
            if np.count_nonzero(hsv[:, :, 1] >= 100) >= 0.6 * w * h and np.median(saturation) < 75:
                return "contour de bande latérale colorée"
    return None


def recognize_glyphs(seg, model, classes, hog, policy=None, *, pad_color=255):
    """Predict in reading order, with optional repair/rejection for a calibrated bundle."""
    predictions = predict_glyphs(seg.char_images_32, model, classes, hog, policy)
    if not policy or not predictions:
        return seg, predictions, []

    candidates = list(zip(seg.char_bboxes, seg.char_images_32, predictions, strict=True))
    merged, decisions = [], []
    index = 0
    while index < len(candidates):
        box, image, vote = candidates[index]
        if policy["repair_splits"] and index + 1 < len(candidates) and vote.char in "1I":
            right, _, other = candidates[index + 1]
            union = _split_union(box, right) if other.char in "1I" else None
            if union and _ink_connects(seg, union, box[2], right[0] - union[0]):
                joined = resize_char_32x32(seg.gray, union, seg.polarity, target_size=tuple(reversed(image.shape)),
                                          pad_color=pad_color)
                repaired = predict_glyphs([joined], model, classes, hog, policy)[0]
                repaired = _check_joined_shape(joined, repaired, model, classes, hog, policy)
                if repaired.char in "MNW" and repaired.distance_ratio <= 0.95:
                    merged.append((union, joined, repaired))
                    decisions.append({"action": "merge", "boxes": [box, right], "before": vote.char + other.char,
                                      "after": repaired.char, "distance_ratio": repaired.distance_ratio})
                    index += 2
                    continue
        merged.append((box, image, vote))
        index += 1

    discarded = list(seg.discarded_bboxes)
    kept = []
    all_boxes = [box for box, _, _ in merged]
    for box, image, vote in merged:
        reason = _artifact_geometry(seg, box, all_boxes) if policy["reject_artifacts"] else None
        if reason and np.isfinite(vote.distance_ratio) and vote.distance_ratio > 1.0:
            discarded.append((box, reason + " et HOG éloigné"))
            decisions.append({"action": "reject", "box": box, "reason": reason, "before": vote.char,
                              "score": vote.score, "distance_ratio": vote.distance_ratio})
        else:
            kept.append((box, image, vote))
    result = replace(seg, char_bboxes=[box for box, _, _ in kept],
                     char_images_32=[image for _, image, _ in kept], discarded_bboxes=discarded)
    return result, [vote for _, _, vote in kept], decisions
