"""Render synthetic plates and verify OpenCV character segments against pixel ground truth."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.segmentation.char_labeler import VALID_CLASSES


@dataclass
class RenderedPlate:
    image: np.ndarray
    ids: np.ndarray
    text: str
    polarity: str
    scene: dict


@dataclass
class VerifiedGlyph:
    label: str
    image: np.ndarray
    index: int
    box: list[int]
    reference_box: list[int]
    iou: float


def font_files():
    directory = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    names = ("ARIALNB.TTF", "arialbd.ttf", "bahnschrift.ttf", "consolab.ttf",
             "FRAMDCN.TTF", "tahomabd.ttf", "verdana.ttf", "framd.ttf")
    fonts = [directory / name for name in names if (directory / name).is_file()]
    try:
        from matplotlib import get_data_path
        fallback = Path(get_data_path()) / "fonts/ttf"
        fonts.extend(path for name in ("DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf", "DejaVuSerif-Bold.ttf")
                     if (path := fallback / name).is_file())
    except ImportError:
        pass
    if len(fonts) < 2:
        raise FileNotFoundError("At least two local fonts are required to build the corpus.")
    return fonts


@lru_cache(maxsize=160)
def _font(path: Path, size: int):
    return ImageFont.truetype(str(path), size)


def _line_masks(text, font_path, size, tracking, width_scale):
    font = _font(font_path, size)
    glyphs = []
    for char in text:
        left, top, right, bottom = font.getbbox(char, anchor="ls")
        bitmap = Image.new("L", (max(1, right - left), max(1, bottom - top)))
        ImageDraw.Draw(bitmap).text((-left, -top), char, font=font, fill=255, anchor="ls")
        width = max(1, round(bitmap.width * width_scale))
        glyphs.append((bitmap.resize((width, bitmap.height), Image.Resampling.LANCZOS), top))
    return glyphs, sum(mask.width for mask, _ in glyphs) + tracking * (len(text) - 1)


def _render_base(rng, font_path, text, two_rows):
    height = 108
    width = int(rng.integers(216, 336) if two_rows else rng.integers(330, 550))
    styles = (
        ((235, 235, 229), (24, 25, 29)),
        ((242, 221, 159), (25, 22, 15)),
        ((226, 234, 239), (29, 43, 56)),
        ((223, 238, 218), (20, 37, 28)),
        ((43, 47, 54), (227, 228, 217)),
    )
    background, ink = styles[int(rng.choice(len(styles), p=[.36, .24, .15, .09, .16]))]
    frame = Image.new("RGB", (width, height), (59, 61, 64))
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((3, 3, width - 4, height - 4), radius=8, fill=background,
                           outline=tuple(int(c * .70) for c in background), width=int(rng.integers(1, 4)))
    band_left = int(rng.integers(16, 31)) if rng.random() < .39 else 0
    band_right = int(rng.integers(14, 29)) if rng.random() < .17 else 0
    for x0, x1 in ((4, band_left), (width - band_right, width - 5)):
        if x1 <= x0:
            continue
        band = (30, 64, 148) if rng.random() < .80 else (146, 38, 44)
        draw.rectangle((x0, 9, x1, height - 10), fill=band)
        draw.ellipse((x0 + 4, 22, x0 + 9, 27), fill=(221, 194, 103))
        if x1 - x0 > 12:
            draw.rectangle((x0 + 4, 72, x1 - 3, 75), fill=(225, 223, 215))
    if rng.random() < .48:
        for x in (band_left + 7, width - band_right - 8):
            y = int(rng.choice((16, 87)))
            draw.ellipse((x - 2, y - 2, x + 3, y + 3), fill=(101, 99, 91), outline=(210, 208, 191))

    available = width - band_left - band_right - (24 if two_rows else 32)
    cut = len(text) // 2
    lines = (text[:cut], text[cut:]) if two_rows else (text,)
    baselines = (49, 89) if two_rows else (int(rng.integers(77, 91)),)
    natural_size = int(rng.integers(35, 51) if two_rows else rng.integers(61, 94))
    tracking = int(rng.integers(1, 9))
    scale = float(rng.uniform(.72, 1.17))
    ids = Image.new("L", (width, height))
    index = 0
    for line, baseline in zip(lines, baselines, strict=True):
        size = natural_size
        glyphs, span = _line_masks(line, font_path, size, tracking, scale)
        while span > available and size > 18:
            size -= 2
            glyphs, span = _line_masks(line, font_path, size, tracking, scale)
        cursor = band_left + (width - band_left - band_right - span) // 2
        cursor += int(rng.integers(-4, 5))
        separating = int(rng.integers(1, len(line))) if tracking >= 5 and rng.random() < .42 else -1
        for pos, (bitmap, top) in enumerate(glyphs):
            if pos == separating:
                draw.rectangle((cursor - tracking + 1, baseline - size // 3,
                                cursor - 2, baseline - size // 3 + 2), fill=ink)
            y = baseline + top
            frame.paste(ink, (cursor, y, cursor + bitmap.width, y + bitmap.height), bitmap)
            index += 1
            ids.paste(index, (cursor, y, cursor + bitmap.width, y + bitmap.height),
                      bitmap.point(lambda p: 255 if p >= 96 else 0))
            cursor += bitmap.width + tracking
    polarity = "dark_on_light" if sum(background) > sum(ink) else "light_on_dark"
    return cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR), np.asarray(ids), polarity, {
        "two_rows": two_rows, "base_size": natural_size, "tracking": tracking, "width_scale": scale,
        "sidebands": [band_left, band_right],
    }


def render_plate(rng, font_path: Path, required_char: str) -> RenderedPlate:
    """Synthesize a registration as an image and a mask of the exact glyph pixels."""
    length = int(rng.integers(5, 9))
    labels = list(rng.choice(VALID_CLASSES, length))
    labels[int(rng.integers(length))] = required_char
    text = "".join(labels)
    plate, ids, polarity, scene = _render_base(rng, font_path, text, rng.random() < .19)
    height, width = ids.shape
    corners = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    # Perspective and rotation share the same homography as the label mask.
    jitter = rng.uniform(-1, 1, (4, 2)).astype(np.float32) * np.float32([width * .028, height * .060])
    angle = float(rng.uniform(-9, 9))
    rotate = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    perspective = cv2.getPerspectiveTransform(corners, corners + jitter)
    transform = np.vstack([rotate, [0, 0, 1]]) @ perspective
    plate = cv2.warpPerspective(plate, transform, (width, height), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
    ids = cv2.warpPerspective(ids, transform, (width, height), flags=cv2.INTER_NEAREST)

    quality = int(rng.integers(27, 96))
    resolution = int(rng.choice((rng.integers(14, 27), rng.integers(27, 46), rng.integers(46, 104)),
                               p=(.24, .31, .45)))
    exposure = float(rng.uniform(.62, 1.17))
    gamma = float(rng.uniform(.81, 1.24))
    slope = float(rng.uniform(-.30, .30))
    noise = float(rng.uniform(0, 8))
    sigma = float(rng.uniform(.25, 1.65)) if rng.random() < .69 else 0.0
    light = (exposure + np.linspace(-slope, slope, width, dtype=np.float32))[None, :, None]
    exposure_image = (plate.astype(np.float32) / 255.0) ** gamma * light * 255.0
    if sigma:
        exposure_image = cv2.GaussianBlur(exposure_image, (0, 0), sigma)
    size = (max(4, round(width * resolution / height)), resolution)
    exposure_image = cv2.resize(exposure_image, size, interpolation=cv2.INTER_AREA)
    exposure_image = np.clip(exposure_image + rng.normal(0, noise, exposure_image.shape), 0, 255).astype(np.uint8)
    ids = cv2.resize(ids, size, interpolation=cv2.INTER_NEAREST)
    ok, encoded = cv2.imencode(".jpg", exposure_image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Failed to encode synthetic image.")
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return RenderedPlate(image, ids, text, polarity, {
        **scene, "font": font_path.name, "angle": angle, "exposure": exposure, "light_gradient": slope,
        "gamma": gamma, "noise_sigma": noise, "blur_sigma": sigma, "jpeg_quality": quality, "height": resolution,
    })


def verified_segments(rendered: RenderedPlate, segmentation) -> list[VerifiedGlyph]:
    """Use coverage, overlap and uniqueness. A segment's position in the text is irrelevant."""
    if segmentation.polarity != rendered.polarity:
        return []
    h, w = segmentation.gray.shape
    ids = cv2.resize(rendered.ids, (w, h), interpolation=cv2.INTER_NEAREST)
    totals = np.bincount(ids.ravel(), minlength=len(rendered.text) + 1)
    references = [cv2.boundingRect((ids == i).astype(np.uint8)) for i in range(1, len(rendered.text) + 1)]
    possible = []
    for box, image in zip(segmentation.char_bboxes, segmentation.char_images_32, strict=True):
        x, y, bw, bh = box
        counts = np.bincount(ids[y:y + bh, x:x + bw].ravel(), minlength=len(totals))
        index = int(np.argmax(counts[1:])) + 1
        pixels = int(counts[index])
        if not pixels or pixels < .78 * totals[index] or sum(counts[1:]) - pixels > .10 * pixels:
            continue
        tx, ty, tw, th = references[index - 1]
        overlap = max(0, min(x + bw, tx + tw) - max(x, tx)) * max(0, min(y + bh, ty + th) - max(y, ty))
        iou = overlap / (tw * th + bw * bh - overlap)
        if iou < .55 or np.std(image) < 10:
            continue
        possible.append(VerifiedGlyph(rendered.text[index - 1], image, index, box, list(references[index - 1]), iou))
    counts = np.bincount([entry.index for entry in possible], minlength=len(totals))
    return [entry for entry in possible if counts[entry.index] == 1]
