"""Experimental, classifier-independent segmentation from original-image coordinates."""

from dataclasses import dataclass
from math import atan2, degrees

import cv2
import numpy as np

from src.segmentation.char_segmenter import resize_char_32x32


@dataclass
class Hypothesis:
    method: str
    polarity: str
    mask: np.ndarray
    rows: list[list[tuple[int, int, int, int]]]
    score: float

    @property
    def boxes(self):
        return [box for row in self.rows for box in row]


@dataclass
class LayoutSegmentation:
    plate: np.ndarray
    gray: np.ndarray
    original_to_plate: np.ndarray
    crop_xyxy: tuple[int, int, int, int]
    rectification: str
    selected: Hypothesis
    hypotheses: list[Hypothesis]

    def glyphs(self, hypothesis=None):
        chosen = hypothesis or self.selected
        return [resize_char_32x32(self.gray, box, chosen.polarity) for box in chosen.boxes]


def _corners(contour):
    points = sorted(contour.reshape(4, 2).tolist(), key=lambda point: point[1])
    tl, tr = sorted(points[:2])
    bl, br = sorted(points[2:])
    return np.float32([tl, tr, br, bl])


def _rectify(plate, detection):
    """Use perspective only for a supported planar perimeter near the detector box."""
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    restored = np.eye(3, dtype=float)
    height, width = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 120)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    dx, dy, dr, db = detection
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
        if cv2.contourArea(contour) < .49 * (dr - dx) * (db - dy):
            break
        poly = cv2.approxPolyDP(contour, .025 * cv2.arcLength(contour, True), True)
        if len(poly) != 4 or not cv2.isContourConvex(poly):
            continue
        tl, tr, br, bl = _corners(poly)
        if (max(abs(float(tl[0]) - dx), abs(float(bl[0]) - dx),
                abs(float(tr[0]) - dr), abs(float(br[0]) - dr)) > .22 * (dr - dx)
                or max(abs(float(tl[1]) - dy), abs(float(tr[1]) - dy),
                       abs(float(bl[1]) - db), abs(float(br[1]) - db)) > .27 * (db - dy)):
            continue
        top, bottom = tr - tl, br - bl
        left, right = bl - tl, br - tr
        skew = max(abs(top[1]), abs(bottom[1]), abs(left[0]), abs(right[0]))
        if skew < max(3, .065 * height):
            continue
        out_w = max(4, round(max(np.linalg.norm(top), np.linalg.norm(bottom))))
        out_h = max(4, round(max(np.linalg.norm(left), np.linalg.norm(right))))
        # Extend the warp's output beyond the detected frame to preserve edge glyphs.
        inset = max(2, round(.08 * out_h))
        target = np.float32([[inset, inset], [out_w + inset, inset],
                             [out_w + inset, out_h + inset], [inset, out_h + inset]])
        matrix = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), target)
        image = cv2.warpPerspective(plate, matrix, (out_w + 2 * inset, out_h + 2 * inset),
                                    borderMode=cv2.BORDER_REPLICATE)
        return image, matrix, "perspective"

    # A rotation requires two long, similarly oriented edge lines on opposite sides.
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, max(14, width // 4),
                            minLineLength=max(12, round(.50 * (dr - dx))),
                            maxLineGap=max(3, round(.09 * width)))
    top_angles, bottom_angles = [], []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            if x2 < x1:
                x1, y1, x2, y2 = x2, y2, x1, y1
            angle = degrees(atan2(int(y2) - int(y1), int(x2) - int(x1)))
            center_y = (int(y1) + int(y2)) / 2
            if abs(angle) <= 22:
                if center_y < dy + .29 * (db - dy):
                    top_angles.append(angle)
                elif center_y > db - .29 * (db - dy):
                    bottom_angles.append(angle)
    if top_angles and bottom_angles:
        top, bottom = min(((a, b) for a in top_angles for b in bottom_angles),
                          key=lambda pair: abs(pair[0] - pair[1]))
        angle = (top + bottom) / 2
        if abs(top - bottom) <= 4 and 2 <= abs(angle) <= 20:
            rotate = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
            corners = cv2.transform(np.float32([[[0, 0], [width, 0], [width, height], [0, height]]]),
                                    rotate)[0]
            offset = np.floor(corners.min(axis=0))
            rotate[:, 2] -= offset
            shape = tuple(np.ceil(corners.max(axis=0) - offset).astype(int))
            image = cv2.warpAffine(plate, rotate, shape, borderMode=cv2.BORDER_REPLICATE)
            return image, np.vstack((rotate, [0, 0, 1])), "rotation"
    return plate, restored, "aucun"


def _masks(gray, low_resolution):
    smooth = cv2.GaussianBlur(gray, (3, 3), .70)
    local = cv2.createCLAHE(1.6, (8, 4)).apply(smooth)
    if low_resolution:
        # Restore local contrast after resampling while retaining native intensity ordering.
        local = cv2.addWeighted(smooth, .45, local, .55, 0)
    block = max(15, (round(gray.shape[0] * .32) | 1))
    for polarity, flag in (("dark_on_light", cv2.THRESH_BINARY_INV),
                           ("light_on_dark", cv2.THRESH_BINARY)):
        yield "otsu", polarity, cv2.threshold(smooth, 0, 255, flag | cv2.THRESH_OTSU)[1]
        for name, size in (("gaussien", block), ("gaussien_fin", max(11, (block // 2) | 1))):
            delta = 5 if flag == cv2.THRESH_BINARY_INV else -5
            yield name, polarity, cv2.adaptiveThreshold(local, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                        flag, size, delta)
        level = cv2.GaussianBlur(local.astype(np.float32), (block, block), 0)
        sigma = np.sqrt(np.maximum(cv2.GaussianBlur(local.astype(np.float32) ** 2, (block, block), 0)
                                   - level ** 2, 0))
        ink = level - local if flag == cv2.THRESH_BINARY_INV else local - level
        yield "contraste_local", polarity, np.where(ink > np.maximum(4, .29 * sigma), 255, 0).astype(np.uint8)


def _clean(mask, plate, region):
    h, w = mask.shape
    x, y, right, bottom = region
    clean = mask.copy()
    clean[:max(0, y - round(.04 * h)), :] = 0
    clean[min(h, bottom + round(.04 * h)):, :] = 0
    clean[:, :max(0, x - round(.015 * w))] = 0
    clean[:, min(w, right + round(.015 * w)):] = 0
    # Only remove long rules near a perimeter, and only saturated side-band columns.
    horizontal = cv2.morphologyEx(clean, cv2.MORPH_OPEN, np.ones((1, max(10, round((right-x) * .50))), np.uint8))
    near_row = (np.arange(h) < y + .20 * (bottom-y)) | (np.arange(h) > bottom - .20 * (bottom-y))
    clean[near_row] &= ~horizontal[near_row]
    hsv = cv2.cvtColor(plate, cv2.COLOR_BGR2HSV)
    colored = (hsv[:, :, 1] > 105) & (hsv[:, :, 2] > 65)
    side = (np.arange(w) < x + (right-x) * .15) | (np.arange(w) > right - (right-x) * .13)
    stripe = side & (colored[max(0, y):min(h, bottom)].mean(axis=0) > .62)
    clean[:, stripe] = 0
    return clean


def _component_boxes(mask, height):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    parts = []
    for idx, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if (.09 * height <= h <= 1.02 * height and w >= 2 and area >= 7
                and w <= 2.25 * h and .08 <= area / (w * h) <= .97):
            parts.append((int(x), int(y), int(w), int(h), idx))
    return parts, labels


def _line_bands(parts, mask, height, expected):
    """Propose row bands from component alignment and horizontal ink activity."""
    bands = []
    dominance = np.count_nonzero(mask, axis=1).astype(np.float32)
    if dominance.size and dominance.max():
        active = np.r_[False, dominance >= max(3, .24 * dominance.max()), False].astype(np.int8)
        starts = np.flatnonzero(np.diff(active) == 1)
        stops = np.flatnonzero(np.diff(active) == -1)
        for start, stop in zip(starts, stops):
            if .20 * height <= stop - start <= .95 * height:
                bands.append((start, stop, 0.0))
    for x, y, w, h, _ in parts:
        if not .22 * height <= h <= .92 * height:
            continue
        center = x + w / 2
        local_slopes = [0.0]
        for a, b, c, d, _ in parts:
            dx = a + c / 2 - center
            if abs(dx) > 1.6 * h and .69 <= d / h <= 1.45:
                slope = (b + d / 2 - y - h / 2) / dx
                if .035 < abs(slope) <= .30:
                    local_slopes.append(float(slope))
        # Nearby slopes represent the same layout. Bin them before scoring.
        for slope in sorted({round(s / .04) * .04 for s in local_slopes}):
            top = y - center * slope
            bands.append((top, top + h, slope))
    if not bands:
        bands.append((expected[1], expected[3], 0.0))
    unique = {}
    for top, bottom, slope in bands:
        key = round(top / 4), round(bottom / 4), round(slope / .04)
        unique.setdefault(key, (top, bottom, slope))
    return unique.values()


def _ink_box(mask, x, y, right, bottom):
    yy, xx = np.nonzero(mask[y:bottom, x:right])
    if not xx.size:
        return None
    return x + int(xx.min()), y + int(yy.min()), int(np.ptp(xx)) + 1, int(np.ptp(yy)) + 1


def _row(mask, labels, parts, band, plate_region):
    top, bottom, slope = band
    height = bottom - top
    selected = []
    for x, y, w, h, idx in parts:
        middle = x + w / 2
        offset = slope * middle
        overlap = max(0, min(y+h, bottom+offset) - max(y, top+offset))
        if .23 * height <= h <= 1.34 * height and overlap / h >= .61:
            selected.append((x, y, w, h, idx))
    if not selected:
        return [], 0.0
    ink = np.zeros_like(mask)
    for x, y, w, h, idx in selected:
        roi = labels[y:y+h, x:x+w]
        ink[y:y+h, x:x+w][roi == idx] = 255
    anchors = [w for _, _, w, h, _ in selected if .64 * height <= h and .25 <= w/h <= .90]
    usual = np.clip(np.median(anchors) if anchors else .54 * height, .33 * height, .78 * height)
    # The vertical ink projection isolates slots, including vertically disconnected pieces.
    projection = np.count_nonzero(ink, axis=0)
    on = np.r_[False, projection > 0, False].astype(np.int8)
    spans = list(zip(np.flatnonzero(np.diff(on) == 1), np.flatnonzero(np.diff(on) == -1)))
    pieces = []
    for x, right in spans:
        cuts = [x, right]
        width = right - x
        if width > max(1.39 * usual, .92 * height):
            values = cv2.blur(projection[x:right].astype(np.float32)[None, :], (3, 1)).ravel()
            max_count = min(4, round(width / usual))
            for index in range(1, max_count):
                center = width * index / max_count
                start = max(2, int(center - .23 * usual))
                stop = min(width - 2, int(center + .23 * usual) + 1)
                if stop <= start:
                    continue
                cut = start + int(np.argmin(values[start:stop]))
                if values[cut] < .37 * height:
                    cuts.append(x + cut)
        bounds = sorted(cuts)
        for left, end in zip(bounds, bounds[1:]):
            box = _ink_box(ink, left, 0, end, mask.shape[0])
            if box:
                pieces.append(box)
    merged = []
    for box in pieces:
        x, y, w, h = box
        if merged:
            a, b, c, d = merged[-1]
            gap = x - (a + c)
            vertical_overlap = max(0, min(b+d, y+h) - max(b, y))
            if (0 <= gap <= .13 * height and min(w, c) < .32 * height
                    and x + w - a <= 1.17 * usual
                    and (min(h, d) < .81 * height or min(w, c) < .15 * height)
                    and (vertical_overlap >= .38 * min(h, d) or min(h, d) < .48 * height)):
                merged[-1] = (a, min(b, y), x + w - a, max(b+d, y+h) - min(b, y))
                continue
        merged.append(box)
    boxes = []
    score = 0.0
    for x, y, w, h in merged:
        middle = x + w / 2
        center_error = abs((y + h / 2) - (top + height / 2 + slope * middle)) / height
        aspect = w / h
        density = np.count_nonzero(ink[y:y+h, x:x+w]) / (w*h)
        if not (.55 <= h / height <= 1.35 and .10 <= aspect <= 1.22 and center_error <= .29):
            continue
        if not .11 <= density <= .96:
            continue
        boxes.append((x, y, w, h))
        score += (1.40 - .85 * abs(1 - h/height) - 1.8 * center_error
                  - .72 * max(0, aspect - .85) - .6 * abs(density - .46))
    if len(boxes) < 2:
        return [], 0.0
    left, y0, right, y1 = plate_region
    row_center = (top + bottom) / 2 + slope * (left + right) / 2
    score *= min(1.0, .62 + height / max(1, y1-y0))
    score -= .9 * abs(row_center - (y0 + y1) / 2) / max(1, y1-y0)
    return boxes, score


def _choose_rows(mask, region):
    height = max(1, region[3] - region[1])
    parts, labels = _component_boxes(mask, height)
    fitted = [_row(mask, labels, parts, band, region)
              for band in _line_bands(parts, mask, height, region)]
    candidates = sorted(((b, score) for b, score in fitted if b),
                        key=lambda record: record[1], reverse=True)
    if not candidates:
        return [], 0.0
    boxes, score = candidates[0]
    rows = [boxes]
    center = np.median([y + h/2 for _, y, _, h in boxes])
    scale = np.median([h for _, _, _, h in boxes])
    for other, quality in candidates[1:]:
        y = np.median([y + h/2 for _, y, _, h in other])
        h = np.median([h for _, _, _, h in other])
        x_overlap = min(boxes[-1][0]+boxes[-1][2], other[-1][0]+other[-1][2]) - max(boxes[0][0], other[0][0])
        if (.78 * (h + scale)/2 <= abs(y-center) <= .76 * height and x_overlap > 0
                and .55 <= h / scale <= 1.8 and quality / len(other) >= .62
                and quality >= .28 * score):
            rows.append(other)
            score += .73 * quality
            break
    rows.sort(key=lambda row: np.median([y + h/2 for _, y, _, h in row]))
    return rows, score


def _polarity_weight(gray, rows, region, polarity):
    """Favor the polarity supported by the dominant tone across each text band."""
    balances = []
    for row in rows:
        h = np.median([box[3] for box in row])
        x = max(region[0], row[0][0] - round(.12 * h))
        right = min(region[2], row[-1][0] + row[-1][2] + round(.12 * h))
        y = max(region[1], int(np.median([box[1] for box in row]) + .10 * h))
        bottom = min(region[3], int(np.median([box[1] + box[3] for box in row]) - .10 * h))
        band = gray[y:bottom, x:right]
        if not band.size:
            continue
        low, mid, high = np.percentile(band, [12, 50, 88])
        if high - low >= 20:
            balances.append((2 * mid - high - low) / (high - low))
    if not balances:
        return 1.0
    signal = float(np.median(balances))
    if polarity == "light_on_dark":
        signal = -signal
    return 1 - .50 * max(0, -signal)


def segment_layout(original, bbox_xyxy):
    """Segment an original image and a YOLO box without using labels or a classifier."""
    if original is None or original.ndim != 3 or original.shape[2] != 3 or not original.size:
        raise ValueError("Expected a nonempty BGR image.")
    x1, y1, x2, y2 = np.asarray(bbox_xyxy, dtype=float)
    image_h, image_w = original.shape[:2]
    if not np.isfinite([x1, y1, x2, y2]).all() or x2-x1 < 3 or y2-y1 < 3:
        raise ValueError("Expected a finite, nonempty detection box.")
    if min(x2, image_w) - max(x1, 0) < 3 or min(y2, image_h) - max(y1, 0) < 3:
        raise ValueError("Detection outside image.")
    px, py = max(1, (x2-x1)*.045), max(1, (y2-y1)*.10)
    left, top = np.maximum(0, np.floor([x1-px, y1-py]).astype(int))
    right, bottom = np.minimum([image_w, image_h], np.ceil([x2+px, y2+py]).astype(int))
    native = original[top:bottom, left:right]
    detection = (x1-left, y1-top, x2-left, y2-top)
    rectified, warp, mode = _rectify(native, detection)
    rh, rw = rectified.shape[:2]
    scale = min(128 / rh, 1100 / rw)
    new_w, new_h = max(2, round(rw * scale)), max(2, round(rh * scale))
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    plate = cv2.resize(rectified, (new_w, new_h), interpolation=interpolation)
    scale_matrix = np.diag([new_w/rw, new_h/rh, 1])
    crop_matrix = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]], dtype=float)
    transform = scale_matrix @ warp @ crop_matrix
    coords = cv2.perspectiveTransform(np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]), transform)[0]
    region = (*np.maximum(0, np.round(coords.min(axis=0)).astype(int)),
              *np.minimum([new_w, new_h], np.round(coords.max(axis=0)).astype(int)))
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    hypotheses = []
    for method, polarity, mask in _masks(gray, y2-y1 < 30):
        clean = _clean(mask, plate, region)
        rows, score = _choose_rows(clean, region)
        score *= _polarity_weight(gray, rows, region, polarity)
        hypotheses.append(Hypothesis(method, polarity, clean, rows, float(score)))
    chosen = max(hypotheses, key=lambda row: row.score)
    return LayoutSegmentation(plate, gray, transform, tuple(map(int, (left, top, right, bottom))),
                              mode, chosen, hypotheses)
