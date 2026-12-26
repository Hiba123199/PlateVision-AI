"""Validate the Roboflow YOLOv8 export and extract a provenance-preserving glyph corpus."""

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import yaml

from src.segmentation.char_labeler import VALID_CLASSES
from src.segmentation.char_segmenter import resize_char_32x32


@dataclass
class Plate:
    file: Path
    group: str
    glyphs: list
    text: str
    registrations: set
    digest: str
    perceptual: int


def registration_keys(group, glyphs):
    xs = np.array([(b[0]+b[2])/2 for _, b in glyphs])
    ys = np.array([(b[1]+b[3])/2 for _, b in glyphs])
    h = float(np.median([b[3]-b[1] for _, b in glyphs]))
    indices = list(range(len(glyphs)))
    by_x = sorted(indices, key=lambda i: xs[i])
    slope = np.polyfit(xs, ys, 1)[0] if np.ptp(xs) > .15 else 0
    corrected_y = ys - slope * (xs - np.median(xs))
    rows = []
    for i in sorted(indices, key=lambda j: corrected_y[j]):
        if not rows or corrected_y[i] - np.median(corrected_y[rows[-1]]) > .60*h:
            rows.append([])
        rows[-1].append(i)
    by_rows = [i for row in rows for i in sorted(row, key=lambda j: xs[j])]
    plain_rows = []
    for i in sorted(indices, key=lambda j: ys[j]):
        if not plain_rows or ys[i] - np.median(ys[plain_rows[-1]]) > .60*h:
            plain_rows.append([])
        plain_rows[-1].append(i)
    by_plain = [i for row in plain_rows for i in sorted(row, key=lambda j: xs[j])]
    ordered = by_rows if len(rows) <= 2 else by_plain
    text = "".join(glyphs[i][0] for i in ordered)
    keys = {"".join(glyphs[i][0] for i in order) for order in (ordered, by_plain, by_x)}
    stem = re.sub(r"(?:[_\-.](?:jpg|jpeg|png))+$", "", group, flags=re.IGNORECASE)
    name = re.sub("[^A-Z0-9]", "", stem.upper())
    if Counter(name) == Counter(text):
        # Only accept the stem as an ordering when its characters agree with the boxes.
        keys.add(name)
        text = name
    return text, keys, ordered


def fingerprints(gray):
    thumbnail = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = np.packbits(thumbnail[:, 1:] > thumbnail[:, :-1])
    return int.from_bytes(bits.tobytes(), "big")


def read_split(root, name):
    image_paths = {p.stem: p for p in (root / name / "images").glob("*.jpg")}
    label_paths = {p.stem: p for p in (root / name / "labels").glob("*.txt")}
    if not image_paths or not label_paths:
        raise ValueError(f"Incomplete Roboflow partition {name}.")
    sizes, coverage, audit = Counter(), Counter(), Counter()
    invalid_examples = []
    records = []
    for stem in sorted(image_paths.keys() & label_paths.keys()):
        file = image_paths[stem]
        source = file.read_bytes()
        gray = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            audit["invalid_images"] += 1
            continue
        height, width = gray.shape
        sizes[f"{width}x{height}"] += 1
        glyphs, seen = [], set()
        for line in label_paths[stem].read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            audit["annotation_lines"] += 1
            try:
                cid, cx, cy, w, h = map(float, line.split())
                x, y, r, b = cx-w/2, cy-h/2, cx+w/2, cy+h/2
                if (not np.isfinite([cid, x, y, r, b]).all() or not cid.is_integer()
                        or not 0 <= cid < len(VALID_CLASSES) or min(w*width, h*height) < 3
                        or min(x,y) < -.002 or max(r,b) > 1.002):
                    raise ValueError("Invalid box or class.")
                box = tuple(map(float, np.clip([x, y, r, b], 0, 1)))
            except ValueError:
                audit["invalid_annotations"] += 1
                if len(invalid_examples) < 8:
                    invalid_examples.append({"file": file.name, "row": line})
                continue
            tag = (VALID_CLASSES[int(cid)], box)
            if tag in seen:
                audit["duplicate_rows"] += 1
                continue
            seen.add(tag)
            glyphs.append(tag)
        box_counts = Counter(box for _, box in glyphs)
        audit["conflicting_same_box_rows"] += sum(box_counts[b] > 1 for _, b in glyphs)
        glyphs = [(label, b) for label, b in glyphs if box_counts[b] == 1]
        if len(glyphs) < 2:
            audit["plates_with_fewer_than_two_annotations"] += 1
            continue
        group = stem.split(".rf.", 1)[0]
        text, keys, order = registration_keys(group, glyphs)
        records.append(Plate(file, group, [glyphs[i] for i in order], text, keys,
                             hashlib.sha256(source).hexdigest(), fingerprints(gray)))
        coverage.update(label for label, _ in glyphs)
    return records, {"image_files": len(image_paths), "label_files": len(label_paths),
                     "missing_labels": len(image_paths.keys() - label_paths.keys()),
                     "orphan_labels": len(label_paths.keys() - image_paths.keys()),
                     "usable_files": len(records), "source_groups": len({r.group for r in records}),
                     "extra_exact_files": len(records) - len({r.digest for r in records}),
                     "image_sizes": dict(sizes), "audit": dict(audit), "invalid_examples": invalid_examples,
                     "counts": {c: coverage[c] for c in VALID_CLASSES}}


def read_export(root):
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8-sig"))
    if data["nc"] != 36 or data["names"] != list(VALID_CLASSES):
        raise ValueError("Unexpected Roboflow class order.")
    train, audit_train = read_split(root, "train")
    valid, audit_valid = read_split(root, "valid")
    return train, valid, {"declared_classes": data["names"], "train": audit_train, "valid": audit_valid}


def quarantine(train, valid, kaggle_root):
    """Keep all source siblings out when any one of them matches another partition."""
    with (kaggle_root / "val_plate_references.csv").open(newline="", encoding="utf-8-sig") as stream:
        kaggle_texts = {row["text"] for row in csv.DictReader(stream) if row["text"]}
    kaggle_views = [fingerprints(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
                    for path in sorted((kaggle_root / "val").glob("*.png"))]
    valid_groups = {r.group for r in valid}
    valid_texts = set().union(*(r.registrations for r in valid))
    valid_hashes = {r.digest for r in valid}
    valid_phashes = [r.perceptual for r in valid]
    reasons = defaultdict(set)
    for r in train:
        if r.group in valid_groups or r.registrations & valid_texts or r.digest in valid_hashes:
            reasons[r.group].add("roboflow_valid_identity")
        if r.registrations & kaggle_texts:
            reasons[r.group].add("kaggle_validation_registration")
        if any((r.perceptual ^ other).bit_count() <= 3 for other in kaggle_views):
            reasons[r.group].add("kaggle_validation_dhash")
        if any((r.perceptual ^ other).bit_count() <= 2 for other in valid_phashes):
            reasons[r.group].add("roboflow_valid_dhash")
    kept = [r for r in train if r.group not in reasons]
    # Also prevent known Kaggle confirmation registrations from selecting a Roboflow variant.
    flagged_valid = {r.group for r in valid if r.registrations & kaggle_texts
                     or any((r.perceptual ^ other).bit_count() <= 3 for other in kaggle_views)}
    safe_valid = [r for r in valid if r.group not in flagged_valid]
    train_seen, val_seen = set(), set()
    independent_train = []
    for r in kept:
        if r.digest not in train_seen:
            independent_train.append(r)
            train_seen.add(r.digest)
    independent_valid = []
    for r in safe_valid:
        if not ({r.group, r.digest} | r.registrations) & val_seen:
            independent_valid.append(r)
            val_seen.update({r.group, r.digest} | r.registrations)
    return independent_train, independent_valid, {
        "excluded_train_groups": len(reasons), "excluded_train_files": len(train)-len(kept),
        "excluded_train_group_reasons": dict(Counter(reason for values in reasons.values() for reason in values)),
        "excluded_valid_groups_against_kaggle": len(flagged_valid),
        "exact_train_files_removed": len(kept)-len(independent_train),
        "remaining_train_groups": len({r.group for r in independent_train}),
        "remaining_valid_registrations": len(independent_valid),
    }


def estimate_stretch(records):
    ratios = [(b[2]-b[0])/(b[3]-b[1]) for r in records for c,b in r.glyphs if c not in "1IJMW"]
    return float(np.clip(.56 / np.median(ratios), 1, 5.0))


def normalized_plate(record, stretch):
    image = cv2.imread(str(record.file), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(image, (round(144*stretch), 144), interpolation=cv2.INTER_AREA)


def oracle_glyphs(record, gray):
    height, width = gray.shape
    for label, normalized in record.glyphs:
        a, b, c, d = normalized
        x, y = max(0, int(np.floor(a*width))), max(0, int(np.floor(b*height)))
        right, bottom = min(width, int(np.ceil(c*width))), min(height, int(np.ceil(d*height)))
        patch = gray[y:bottom, x:right]
        if patch.size < 16 or min(patch.shape) < 3 or np.ptp(patch) < 12:
            continue
        edge = max(1, min(patch.shape)//9)
        rim = np.concatenate([patch[:edge].ravel(), patch[-edge:].ravel(), patch[:, :edge].ravel(),
                              patch[:, -edge:].ravel()])
        lo, hi = np.percentile(patch, [10, 90])
        polarity = "light_on_dark" if np.median(rim) < (lo+hi)/2 else "dark_on_light"
        yield label, resize_char_32x32(gray, [x,y,right-x,bottom-y], polarity), normalized


def build_corpus(train, stretch, output, limit=450):
    """Cap each class after sampling across source groups, keeping annotated coordinates fixed."""
    rng = np.random.default_rng(42)
    order = rng.permutation(len(train))
    seen = defaultdict(set)
    counts = Counter()
    samples, manifest = [], []
    groups = defaultdict(list)
    for index in order:
        groups[train[index].group].append(int(index))
    indexes = [g[repeat] for repeat in range(max(map(len, groups.values())))
               for g in groups.values() if repeat < len(g)]
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for index in indexes:
            record = train[index]
            if not any(counts[c] < limit and record.group not in seen[c] for c, _ in record.glyphs):
                continue
            gray = normalized_plate(record, stretch)
            for label, glyph, bbox in oracle_glyphs(record, gray):
                if counts[label] == limit or record.group in seen[label]:
                    continue
                seen[label].add(record.group)
                counts[label] += 1
                samples.append((label, glyph))
                path = f"{label}/{counts[label]:04d}.png"
                ok, png = cv2.imencode(".png", glyph)
                if not ok:
                    raise ValueError(f"Cannot encode {path}.")
                archive.writestr(path, png.tobytes())
                manifest.append({"file": path, "source": record.file.name, "source_group": record.group,
                                 "normalized_xyxy": bbox})
            if all(counts[c] == limit for c in VALID_CLASSES):
                break
        archive.writestr("manifest.json", json.dumps({"width_to_height": stretch, "samples": manifest}))
    return samples, {label: counts[label] for label in VALID_CLASSES}
