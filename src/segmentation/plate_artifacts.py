"""Geometry and colour checks for non-character contours on a plate."""

from __future__ import annotations

import cv2
import numpy as np


def _blue_edge_bands(bgr: np.ndarray) -> list[tuple[int, int]]:
    """Find tall blue strips reaching the side of a crop, including a small frame gap."""
    height, width = bgr.shape[:2]
    blue = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), (95, 85, 42), (135, 255, 255))
    tall_columns = (np.count_nonzero(blue, axis=0) >= 0.55 * height).astype(np.uint8)
    tall_columns = cv2.morphologyEx(tall_columns[None, :], cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))[0]
    edges = np.flatnonzero(np.diff(np.r_[0, tall_columns, 0]))
    return [(int(start), int(end)) for start, end in zip(edges[::2], edges[1::2], strict=True)
            if 0.022 * width <= end - start <= 0.19 * width
            and min(start, width - end) <= 0.045 * width]


def partition_character_boxes(
    plate: np.ndarray, mask: np.ndarray, boxes: list[list[int]],
) -> tuple[list[list[int]], list[tuple[list[int], str]]]:
    """Keep the reading order and return a reason for each discarded box.

    Use strokes inside the candidate box to avoid treating an inflated projection
    box as the actual extent of a dash. The plate text and classifier play no role.
    """
    if not boxes:
        return [], []
    height, width = mask.shape
    bands = _blue_edge_bands(plate)
    ink = []
    for x, y, w, h in boxes:
        ix, iy, iw, ih = cv2.boundingRect(mask[y:y + h, x:x + w])
        ink.append((x + ix, y + iy, iw, ih))

    kept, discarded = [], []
    for i, (box, (x, y, w, h)) in enumerate(zip(boxes, ink, strict=True)):
        if w == 0 or h == 0:
            discarded.append((box, "masque vide"))
            continue
        if any(max(0, min(x + w, end) - max(x, start)) >= 0.74 * w for start, end in bands):
            discarded.append((box, "bande latérale bleue"))
            continue

        center = y + h / 2
        peers = [(px, ph) for j, (px, py, pw, ph) in enumerate(ink)
                 if i != j and 0.22 * height <= ph and 0.16 <= pw / ph <= 1.25
                 and abs(center - py - ph / 2) <= 0.32 * ph]
        row_height = float(np.median([ph for _, ph in peers])) if len(peers) >= 2 else None
        at_side = min(x, width - x - w) <= 0.045 * width
        at_top_bottom = min(y, height - y - h) <= 0.18 * height
        reason = None
        if at_top_bottom and w >= 0.30 * width and w >= 4 * h:
            reason = "bordure horizontale"
        elif at_side and w <= 0.19 * h and h >= 0.50 * height and row_height and h >= 1.18 * row_height:
            reason = "bordure latérale fine"
        elif row_height and h <= 0.46 * row_height and w >= 1.5 * h:
            reason = "trait court ou tiret"
        elif (row_height and max(w, h) <= 0.50 * row_height
              and any(px < x for px, _ in peers) and any(px > x for px, _ in peers)):
            reason = "petit contour entre caractères"
        if reason:
            discarded.append((box, reason))
        else:
            kept.append(box)
    return kept, discarded
