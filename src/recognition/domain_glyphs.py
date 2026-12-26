"""Shared glyph normalization and train-only degradation for Kaggle transfer."""

from collections import defaultdict
import cv2
import numpy as np

from src.preprocessing.image_preprocessing import letterbox_image
from src.segmentation.char_segmenter import segment_plate


def ink(image):
    blurred = cv2.GaussianBlur(image, (3, 3), .40)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return np.zeros_like(image)
    area = stats[1:, cv2.CC_STAT_AREA]
    keep = np.flatnonzero(area >= max(6, .13 * area.max())) + 1
    return np.uint8(np.isin(labels, keep)) * 255


def canonical(image):
    """Center the foreground on a 32×32 canvas with isotropic resizing."""
    mask = ink(image)
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 1:
        return image.copy()
    crop = image[max(0,y-1):y+h+1, max(0,x-1):x+w+1]
    lo, hi = np.percentile(crop, [2, 95])
    if hi - lo > 16:
        crop = np.clip((crop.astype(np.float32)-lo)*(255/(hi-lo)), 0, 255).astype(np.uint8)
    image_28, _ = letterbox_image(crop, target_size=(28, 28), color=(255, 255, 255))
    return cv2.copyMakeBorder(image_28, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)


def measures(image):
    mask = ink(image)
    x, y, w, h = cv2.boundingRect(mask)
    if not min(w, h):
        return None
    box = image[y:y+h, x:x+w]
    d = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    thickness = 2 * np.quantile(d[d > 0], .75) / h
    lo, hi = np.percentile(box, [10, 90])
    expanded = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    ring = (expanded > 0) & (mask == 0)
    edges_x = cv2.Sobel(image, cv2.CV_32F, 1, 0) / 8
    edges_y = cv2.Sobel(image, cv2.CV_32F, 0, 1) / 8
    gradients = np.hypot(edges_x, edges_y)[ring]
    ring_background = (cv2.dilate(expanded, np.ones((5,5), np.uint8)) > 0) & (expanded == 0)
    residual = np.abs(image.astype(float)-cv2.medianBlur(image, 3))
    return {"aspect": w/h, "ink_height": h, "stroke": float(thickness), "contrast": float(hi-lo),
            "edge_gradient": float(np.median(gradients)) if gradients.size else 0.0,
            "background_noise": float(np.quantile(residual[ring_background], .75)) if ring_background.any() else 0.0}


def grouped_metrics(labeled):
    groups = defaultdict(list)
    for label, image in labeled:
        metrics = measures(image)
        if metrics is not None:
            groups[label].append(metrics)
    return groups


def profile_training_plates(crops, config):
    """Measure native support and acquisition traces on train-only Kaggle sources."""
    profiles = {}
    for path in sorted(crops):
        image = cv2.imread(str(path))
        if image is None or min(image.shape[:2]) < 8:
            continue
        segmentation = segment_plate(image, config)
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ratio_x, ratio_y = w/segmentation.gray.shape[1], h/segmentation.gray.shape[0]
        glyphs = []
        for x, y, width, height in segmentation.char_bboxes:
            left, top = int(x*ratio_x), int(y*ratio_y)
            right, bottom = min(w, int(np.ceil((x+width)*ratio_x))), min(h, int(np.ceil((y+height)*ratio_y)))
            crop = gray[top:bottom, left:right]
            if min(crop.shape) < 4:
                continue
            residual = np.abs(crop.astype(float)-cv2.medianBlur(crop, 3))
            contrast = np.percentile(crop, 90)-np.percentile(crop, 10)
            if contrast < 15:
                continue
            glyphs.append({"native_height": bottom-top, "native_width": right-left, "native_contrast": float(contrast),
                           "native_noise": float(np.quantile(residual,.5)),
                           "polarity": segmentation.polarity})
        profiles[path.stem] = {"glyphs": glyphs, "height":h, "width":w}
    return profiles


def target_profiles(labeled, sources, profiles):
    raw = [m for source in sorted(sources) if source in profiles for m in profiles[source]["glyphs"]]
    appearance = grouped_metrics(labeled)
    pooled = [m for values in appearance.values() for m in values]
    return raw, appearance, pooled


def adapt(image, label, targets, rng, style):
    """Match target acquisition only, or acquisition and measured stroke thickness."""
    raw, class_profiles, pooled = targets
    if not raw or not pooled:
        raise ValueError("Missing Kaggle training profiles.")
    image = canonical(image)
    sample = raw[int(rng.integers(len(raw)))]
    pool = class_profiles.get(label) or pooled
    glyph_style = pool[int(rng.integers(len(pool)))]
    current = measures(image)
    if current is None:
        return image
    if style == "acquisition_stroke":
        delta = glyph_style["stroke"] - current["stroke"]
        morph = cv2.erode if delta > 0 else cv2.dilate
        shifted = morph(image, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        image = cv2.addWeighted(image, 1-min(.46, 4*abs(delta)), shifted, min(.46, 4*abs(delta)), 0)
    if sample["native_height"] < current["ink_height"]:
        side = max(7, min(32, round(32*sample["native_height"]/current["ink_height"])))
        small = cv2.resize(image, (side,side), interpolation=cv2.INTER_AREA)
        image = cv2.resize(small, (32,32), interpolation=cv2.INTER_CUBIC)
    edge_ratio = (glyph_style["edge_gradient"] + 2) / (current["edge_gradient"] + 2)
    if edge_ratio < .85:
        image = cv2.GaussianBlur(image, (5,5), float(np.clip(.45 + .8*(1-edge_ratio), .45, 1.15)))
    if current["contrast"] > glyph_style["contrast"] + 16:
        factor = np.clip(glyph_style["contrast"]/current["contrast"], .55, 1)
        image = np.clip(255 - (255-image.astype(float))*factor, 0, 255).astype(np.uint8)
    noise = np.clip(sample["native_noise"]*255/max(30,sample["native_contrast"]), 0, 9)
    pixels = image.astype(float) + rng.normal(0, noise, image.shape)
    return np.clip(pixels, 0, 255).astype(np.uint8)
