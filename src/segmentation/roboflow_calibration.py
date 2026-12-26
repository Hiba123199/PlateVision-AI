"""Calibrate the choice of OpenCV contour hypotheses on annotated glyphs."""

from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from src.recognition.roboflow_characters import normalized_plate
from src.segmentation.char_segmenter import resize_char_32x32, segment_plate
from src.segmentation.evaluate_layout import box_polygon, measure, project, summarize
from src.segmentation.layout_segmenter import segment_layout


@dataclass
class Proposal:
    name: str
    polarity: str
    gray: np.ndarray
    boxes: list
    original_boxes: np.ndarray
    rows: int
    score: float
    mask: np.ndarray

    def glyphs(self):
        return [resize_char_32x32(self.gray, b, self.polarity) for b in self.boxes]


def proposals(image, config):
    h, w = image.shape[:2]
    if h < 3 or w < 3:
        return []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    settings = config["segmentation"]
    if h >= settings["min_plate_height"] and w >= settings["min_plate_width"]:
        old = segment_plate(image, config)
        size = np.diag([w/old.gray.shape[1], h/old.gray.shape[0], 1])
        baseline = Proposal("active", old.polarity, old.gray, old.char_bboxes,
                            project([box_polygon(b) for b in old.char_bboxes], size),
                            1, 0.0, old.morphed)
    else:
        baseline = Proposal("active", "dark_on_light", gray, [], np.empty((0, 4, 2), np.float32),
                            0, 0.0, np.zeros_like(gray))
    layout = segment_layout(image, [0, 0, w, h])
    inverse = np.linalg.inv(layout.original_to_plate)
    return [baseline] + [
        Proposal(choice.method, choice.polarity, layout.gray, choice.boxes,
                 project([box_polygon(b) for b in choice.boxes], inverse), len(choice.rows), choice.score, choice.mask)
        for choice in layout.hypotheses
    ]


def shape_features(proposal):
    h, w = proposal.gray.shape
    boxes = np.asarray(proposal.boxes, dtype=float).reshape(-1, 4)
    n = len(boxes)
    method = [(proposal.name == name) for name in ("active", "otsu", "gaussien", "gaussien_fin", "contraste_local")]
    descriptor = [*method, proposal.polarity == "dark_on_light", proposal.rows, n, proposal.score/max(1,n),
                  np.count_nonzero(proposal.mask)/proposal.mask.size]
    if not n:
        return [*descriptor, *[0.0] * 11]
    x, y, widths, heights = boxes.T
    aspect = widths/heights
    margins = (x.min()/w, 1 - (x+widths).max()/w)
    fill = [np.count_nonzero(proposal.mask[int(v):int(v+t), int(u):int(u+s)])/(s*t)
            for u,v,s,t in boxes]
    median_h = np.median(heights)
    return [*descriptor, median_h/h, np.std(heights)/median_h, np.median(aspect), np.std(aspect),
            np.median(fill), np.std(fill), *margins, np.sum(widths)/w,
            (y+heights/2).mean()/h, float(np.mean(aspect < .22))]


def _rank_choices(options, model):
    scores = model.predict([shape_features(variant) for variant in options])
    for i, variant in enumerate(options):
        if not variant.boxes:
            scores[i] = 0.0
    return scores


def choose(options, model, margin):
    if not options:
        return None
    predictions = _rank_choices(options, model)
    alternative = int(np.argmax(predictions[1:])) + 1
    return options[alternative] if predictions[alternative] > predictions[0] + margin else options[0]


def reference_polygons(record, shape):
    h, w = shape
    return np.float32([box_polygon([a*w,b*h,(c-a)*w,(d-b)*h]) for _,(a,b,c,d) in record.glyphs])


def calibrate(train, stretch, config, n=220):
    """Choose the switch margin on separate source plates within Roboflow train."""
    order = np.random.default_rng(42).permutation(len(train))
    used = set()
    rows = []
    for i in order:
        record = train[i]
        if ({record.group} | record.registrations) & used:
            continue
        used.update({record.group} | record.registrations)
        gray = normalized_plate(record, stretch)
        options = proposals(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), config)
        expected = reference_polygons(record, gray.shape)
        scores = [measure(expected, p.original_boxes) for p in options]
        rows.append(([shape_features(p) for p in options], scores))
        if len(rows) == n:
            break
    boundary = int(.75 * len(rows))
    fit, check = rows[:boundary], rows[boundary:]
    model = RandomForestRegressor(n_estimators=100, max_depth=9, min_samples_leaf=7, random_state=42, n_jobs=2)
    model.fit(np.concatenate([v for v,_ in fit]),
              [2*s["matches"] / (s["reference"]+s["segments"]) for _, stats in fit for s in stats])
    choices = []
    for margin in (0.0, .025, .05, .08, .12, .18, .25):
        records = []
        for features, stats in check:
            scores = model.predict(features)
            best = max(range(1, len(scores)), key=lambda i: scores[i] if stats[i]["segments"] else 0)
            records.append(stats[best] if scores[best] > scores[0]+margin and stats[best]["segments"] else stats[0])
        choices.append({"margin":margin, "geometry":summarize(records)})
    baseline = summarize([stats[0] for _,stats in check])
    best = max(choices, key=lambda c: (c["geometry"]["f1"], c["margin"]))
    return model, best["margin"], {"fit_plates":len(fit), "margin_plates":len(check), "baseline":baseline,
                                    "trials":choices, "selected":best}
