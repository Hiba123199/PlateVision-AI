"""OpenCV image preprocessing: aspect-ratio-preserving letterboxing, bbox adaptation, and morphology."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np


_KERNEL_SHAPES = {
    "rect": cv2.MORPH_RECT,
    "ellipse": cv2.MORPH_ELLIPSE,
    "cross": cv2.MORPH_CROSS,
}


@dataclass(frozen=True)
class LetterboxTransform:
    """Metadata describing the affine transform applied by letterboxing."""

    scale: float
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int
    orig_width: int
    orig_height: int
    target_width: int
    target_height: int


def letterbox_image(
    image: np.ndarray,
    target_size: tuple[int, int] = (320, 320),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, LetterboxTransform]:
    """Resize an image to target_size (width, height) preserving aspect ratio via letterboxing."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")

    target_w, target_h = int(target_size[0]), int(target_size[1])
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}")

    orig_h, orig_w = image.shape[:2]
    scale = min(target_w / orig_w, target_h / orig_h)

    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    # Use exact effective scale factors if rounding nudged a dimension by <1px
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    if (new_w, new_h) != (orig_w, orig_h):
        resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    else:
        resized = image.copy()

    dw = target_w - new_w
    dh = target_h - new_h
    pad_left = dw // 2
    pad_right = dw - pad_left
    pad_top = dh // 2
    pad_bottom = dh - pad_top

    border_val: int | tuple[int, int, int]
    if image.ndim == 2:
        border_val = int(color[0])
    else:
        border_val = (int(color[0]), int(color[1]), int(color[2]))

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=border_val,
    )

    transform = LetterboxTransform(
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        orig_width=orig_w,
        orig_height=orig_h,
        target_width=target_w,
        target_height=target_h,
    )
    return padded, transform


def transform_bboxes_letterbox(
    bboxes_xyxy: Iterable[Sequence[float]],
    transform: LetterboxTransform,
) -> list[list[float]]:
    """Transform [xmin, ymin, xmax, ymax] bounding boxes into the letterboxed coordinate space."""
    scale_x = (transform.target_width - transform.pad_left - transform.pad_right) / transform.orig_width
    scale_y = (transform.target_height - transform.pad_top - transform.pad_bottom) / transform.orig_height

    transformed: list[list[float]] = []
    for box in bboxes_xyxy:
        xmin, ymin, xmax, ymax = (float(v) for v in box[:4])
        new_xmin = max(0.0, min(float(transform.target_width), xmin * scale_x + transform.pad_left))
        new_ymin = max(0.0, min(float(transform.target_height), ymin * scale_y + transform.pad_top))
        new_xmax = max(0.0, min(float(transform.target_width), xmax * scale_x + transform.pad_left))
        new_ymax = max(0.0, min(float(transform.target_height), ymax * scale_y + transform.pad_top))

        if new_xmax <= new_xmin or new_ymax <= new_ymin:
            raise ValueError(
                f"Degenerate bounding box after letterbox transform: "
                f"orig={box} -> ({new_xmin}, {new_ymin}, {new_xmax}, {new_ymax})"
            )
        transformed.append([new_xmin, new_ymin, new_xmax, new_ymax])
    return transformed


def inverse_transform_bboxes_letterbox(
    bboxes_xyxy: Iterable[Sequence[float]],
    transform: LetterboxTransform,
) -> list[list[float]]:
    """Map [xmin, ymin, xmax, ymax] boxes from letterboxed space back to original image coordinates."""
    scale_x = (transform.target_width - transform.pad_left - transform.pad_right) / transform.orig_width
    scale_y = (transform.target_height - transform.pad_top - transform.pad_bottom) / transform.orig_height

    restored: list[list[float]] = []
    for box in bboxes_xyxy:
        xmin, ymin, xmax, ymax = (float(v) for v in box[:4])
        orig_xmin = max(0.0, min(float(transform.orig_width), (xmin - transform.pad_left) / scale_x))
        orig_ymin = max(0.0, min(float(transform.orig_height), (ymin - transform.pad_top) / scale_y))
        orig_xmax = max(0.0, min(float(transform.orig_width), (xmax - transform.pad_left) / scale_x))
        orig_ymax = max(0.0, min(float(transform.orig_height), (ymax - transform.pad_top) / scale_y))

        if orig_xmax > orig_xmin and orig_ymax > orig_ymin:
            restored.append([orig_xmin, orig_ymin, orig_xmax, orig_ymax])
    return restored


def xyxy_to_yolo(
    bbox_xyxy: Sequence[float],
    img_width: int,
    img_height: int,
    class_id: int = 0,
) -> tuple[int, float, float, float, float]:
    """Convert [xmin, ymin, xmax, ymax] pixel coordinates to normalized YOLO format."""
    xmin, ymin, xmax, ymax = (float(v) for v in bbox_xyxy[:4])
    x_center = ((xmin + xmax) / 2.0) / img_width
    y_center = ((ymin + ymax) / 2.0) / img_height
    width = (xmax - xmin) / img_width
    height = (ymax - ymin) / img_height

    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    width = max(0.0, min(1.0, width))
    height = max(0.0, min(1.0, height))
    return int(class_id), x_center, y_center, width, height


def yolo_to_xyxy(
    yolo_box: Sequence[float],
    img_width: int,
    img_height: int,
) -> tuple[float, float, float, float]:
    """Convert normalized YOLO [x_center, y_center, width, height] back to [xmin, ymin, xmax, ymax]."""
    xc, yc, w, h = (float(v) for v in yolo_box[:4])
    xmin = (xc - w / 2.0) * img_width
    ymin = (yc - h / 2.0) * img_height
    xmax = (xc + w / 2.0) * img_width
    ymax = (yc + h / 2.0) * img_height
    return xmin, ymin, xmax, ymax


def apply_morphology(
    image: np.ndarray,
    apply_opening: bool = False,
    apply_closing: bool = False,
    kernel_size: tuple[int, int] = (3, 3),
    kernel_shape: str = "rect",
    iterations: int = 1,
) -> np.ndarray:
    """Apply optional morphological opening and/or closing using OpenCV."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")

    if not apply_opening and not apply_closing:
        return image.copy()

    shape_key = kernel_shape.lower()
    if shape_key not in _KERNEL_SHAPES:
        raise ValueError(f"Unsupported kernel_shape '{kernel_shape}'. Expected one of {list(_KERNEL_SHAPES)}")

    kw, kh = int(kernel_size[0]), int(kernel_size[1])
    if kw <= 0 or kh <= 0:
        raise ValueError(f"kernel_size must be positive, got {kernel_size}")

    kernel = cv2.getStructuringElement(_KERNEL_SHAPES[shape_key], (kw, kh))
    result = image.copy()
    if apply_opening:
        result = cv2.morphologyEx(result, cv2.MORPH_OPEN, kernel, iterations=int(iterations))
    if apply_closing:
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel, iterations=int(iterations))
    return result


def preprocess_image(
    image: np.ndarray,
    target_size: tuple[int, int] = (320, 320),
    letterbox_color: tuple[int, int, int] = (114, 114, 114),
    apply_opening: bool = False,
    apply_closing: bool = False,
    kernel_size: tuple[int, int] = (3, 3),
    kernel_shape: str = "rect",
    morph_iterations: int = 1,
) -> tuple[np.ndarray, LetterboxTransform]:
    """Run full Phase 1 image preprocessing: 320x320 letterbox + optional morphological ops."""
    letterboxed, transform = letterbox_image(
        image=image,
        target_size=target_size,
        color=letterbox_color,
    )
    processed = apply_morphology(
        letterboxed,
        apply_opening=apply_opening,
        apply_closing=apply_closing,
        kernel_size=kernel_size,
        kernel_shape=kernel_shape,
        iterations=morph_iterations,
    )
    return processed, transform
