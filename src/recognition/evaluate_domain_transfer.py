"""Run a train-only domain adaptation study and a frozen registration evaluation."""

from collections import Counter, defaultdict
import csv
from html import escape
import json
from pathlib import Path
import re
from zipfile import ZipFile

import cv2
import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from src.detection.plate_extractor import crop_plate_from_original
from src.evaluation.detection_eval import compute_iou_xyxy
from src.recognition.audit_received_archive import oracle_validation
from src.recognition.domain_glyphs import adapt, canonical, grouped_metrics, profile_training_plates, target_profiles
from src.recognition.evaluate_roboflow import decode, feature_sequences, matrices, predict
from src.recognition.pipeline import PlateRecognitionPipeline
from src.recognition.run_coverage import paired_cer_interval
from src.recognition.run_diagnostic import _png_tag
from src.recognition.run_manual_audit import local_polygons, manual_crops
from src.recognition.run_synthetic import plate_metrics, real_data
from src.recognition.train_knn import build_knn_pipeline
from src.recognition.validation_optimizer import _features, _model_hash
from src.segmentation.char_labeler import VALID_CLASSES
from src.segmentation.char_segmenter import segment_plate
from src.segmentation.evaluate_layout import PAGE, box_polygon, measure, overlay, project, summarize
from src.utils import load_config, resolve_path


SEED = 204
EXPERIMENTS = {
    "kaggle_raw": ("raw", 0),
    "combined_raw": ("raw", None),
    "kaggle_harmonized": ("harmonized", 0),
    "harmonized_1x": ("harmonized", 1),
    "acquisition_0.5x": ("acquisition", .5),
    "acquisition_1x": ("acquisition", 1),
    "acquisition_2x": ("acquisition", 2),
    "acquisition_stroke_1x": ("acquisition_stroke", 1),
}


def canonical_text(value):
    return re.sub("[^A-Z0-9]", "", value.upper())


def _signature(value):
    return "".join(sorted(value))


def known_holdout_matches(characters, roboflow, reserved):
    signatures = {_signature(v) for v in reserved}
    kaggle_sources = set()
    with (characters / "manual_validation.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "train" and _signature(canonical_text(row["plate_ocr_context"])) in signatures:
                kaggle_sources.add(row["plate_stem"])
    roboflow_groups = set()
    for path in (roboflow / "train" / "labels").glob("*.txt"):
        tokens = [line.split()[0] for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        classes = [int(float(token)) for token in tokens]
        if not all(0 <= cid < len(VALID_CLASSES) for cid in classes):
            continue
        if _signature("".join(VALID_CLASSES[cid] for cid in classes)) in signatures:
            roboflow_groups.add(path.stem.split(".rf.",1)[0])
    return kaggle_sources, roboflow_groups


def load_export_crops(archive, bad_groups):
    with ZipFile(archive) as source:
        rows = json.loads(source.read("manifest.json"))["samples"]
        glyphs, relevant = [], []
        for row in rows:
            if row["source_group"] in bad_groups:
                continue
            image = cv2.imdecode(np.frombuffer(source.read(row["file"]), np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape != (32,32):
                raise ValueError(f"Invalid glyph: {row['file']}")
            glyphs.append((row["file"].split("/")[0], image))
            relevant.append(row)
    return glyphs, relevant, len(rows)-len(glyphs)


def raw_roboflow_metrics(root, provenance):
    """Read a seeded sample of original annotated train boxes, before the 32px crop."""
    indexes = np.random.default_rng(SEED).permutation(len(provenance))
    seen = set()
    profiles = []
    for index in indexes:
        row = provenance[index]
        if row["source_group"] in seen:
            continue
        seen.add(row["source_group"])
        image = cv2.imread(str(root / "train" / "images" / row["source"]), cv2.IMREAD_GRAYSCALE)
        h,w = image.shape
        x,y,r,b = row["normalized_xyxy"]
        crop = image[int(y*h):int(np.ceil(b*h)),int(x*w):int(np.ceil(r*w))]
        if min(crop.shape) < 4:
            continue
        lo, hi = np.percentile(crop, [10,90])
        border = np.concatenate((crop[0], crop[-1], crop[:,0], crop[:,-1]))
        noise = np.abs(crop.astype(float)-cv2.medianBlur(crop,3))
        profiles.append({"native_height":crop.shape[0], "native_width":crop.shape[1],
                         "native_contrast":float(hi-lo), "native_noise":float(np.median(noise)),
                         "polarity":"dark_on_light" if np.median(border) >= (lo+hi)/2 else "light_on_dark"})
        if len(profiles) == 500:
            break
    return profiles


def annotation_overlap(root, provenance):
    annotations = {}
    coverage = Counter()
    limits = (.01, .15, .30, .50)
    for row in provenance:
        source = row["source"]
        if source not in annotations:
            path = root / "train" / "labels" / Path(source).with_suffix(".txt").name
            records = []
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    _, x, y, w, h = map(float,line.split())
                    records.append((x-w/2, y-h/2, x+w/2, y+h/2))
            annotations[source] = records
        x,y,r,b = patch = row["normalized_xyxy"]
        neighbors = [box for box in annotations[source]
                     if max(abs(u-v) for u,v in zip(box,patch,strict=True)) > .002]
        largest = max((max(0,min(box[2],r)-max(box[0],x))*max(0,min(box[3],b)-max(box[1],y))
                       / ((r-x)*(b-y)) for box in neighbors), default=0.0)
        for limit in limits:
            coverage[str(limit)] += largest >= limit
    return {"crops":len(provenance),"at_least_fraction_of_selected_box":dict(coverage)}


def quantiles(profile):
    return {key: [float(v) for v in np.quantile([row[key] for row in profile],[.10,.50,.90])]
            for key in profile[0] if key != "polarity"}


def comparable_statistics(kaggle, roboflow, hog):
    k, r = grouped_metrics(kaggle), grouped_metrics(roboflow)
    classes = sorted(k.keys() & r.keys())
    medians = {}
    for metric in k[classes[0]][0]:
        medians[metric] = {
            "kaggle": float(np.median([np.median([v[metric] for v in k[c]]) for c in classes])),
            "roboflow": float(np.median([np.median([v[metric] for v in r[c]]) for c in classes])),
        }
    rng = np.random.default_rng(SEED)
    layouts = {}
    for name, rows in (("kaggle",kaggle),("roboflow",roboflow)):
        groups = defaultdict(list)
        for label,image in rows:
            groups[label].append(image)
        layouts[name] = {}
        for c in classes:
            images = [groups[c][i] for i in rng.permutation(len(groups[c]))[:40]]
            layouts[name][c] = _features(images,hog).mean(axis=0)
    distances = {}
    for c in classes:
        x,y = layouts["kaggle"][c], layouts["roboflow"][c]
        distances[c] = float(1 - np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)))
    return {"class_balanced_medians":medians, "common_classes":len(classes), "hog_centroid_cosine_distance":distances}


def train_variants(known, robo, profile, hog, params):
    source = defaultdict(list)
    rng = np.random.default_rng(SEED)
    for index in rng.permutation(len(robo)):
        source[robo[index][0]].append(index)
    counts = Counter(row.label for row in known)
    raw_kaggle = [(r.label,r.image) for r in known]
    standardized = [(c,canonical(im)) for c,im in raw_kaggle]
    stylized = target_profiles(standardized, {row.plate for row in known}, profile)
    base = {"raw": matrices(raw_kaggle,hog), "harmonized":matrices(standardized,hog)}
    r_raw = matrices(robo,hog)
    selected = {}
    for ratio in (.5,1,2):
        selected[ratio] = [i for c, order in sorted(source.items())
                           for i in order[:max(6,round(ratio*counts[c]))]]
    cache = {("raw",None):r_raw}
    wide = selected[2]
    # Shared draws isolate the effect of the source balance from the perturbation.
    acquired = [(robo[i][0],adapt(robo[i][1],robo[i][0],stylized,
                                  np.random.default_rng(SEED+i),"acquisition")) for i in wide]
    adapted_x, adapted_y = matrices(acquired,hog)
    inverse = {idx: offset for offset, idx in enumerate(wide)}
    for ratio, indexes in selected.items():
        locations = [inverse[i] for i in indexes]
        cache["acquisition",ratio] = adapted_x[locations], adapted_y[locations]
    cache["harmonized",1] = matrices([(robo[i][0],canonical(robo[i][1])) for i in selected[1]],hog)
    cache["acquisition_stroke",1] = matrices([(robo[i][0],adapt(
        robo[i][1],robo[i][0],stylized,np.random.default_rng(SEED+i),"acquisition_stroke"))
        for i in selected[1]],hog)
    models, training = {}, {}
    for name, (style,ratio) in EXPERIMENTS.items():
        x,y = base["raw" if style == "raw" else "harmonized"]
        count_robo = 0
        if ratio != 0:
            add, labels = cache[style,ratio]
            count_robo = len(labels)
            x, y = np.concatenate([x,add]), np.r_[y,labels]
        model = build_knn_pipeline(**params)
        model.fit(x,y)
        models[name] = model
        training[name] = {"kaggle":len(known),"roboflow":count_robo,
                          "coverage":{c:int(np.sum(y==i)) for i,c in enumerate(VALID_CLASSES)}}
    return models, training, stylized


def classifier_metrics(actual, truth):
    accuracy = sum(x==y for x,y in zip(actual,truth,strict=True)) / len(truth)
    return {"accuracy":accuracy,"n":len(truth),"correct":round(accuracy*len(truth)),
            "macro_f1":float(f1_score(truth,actual,labels=sorted(set(truth)),average="macro",zero_division=0)),
            "confusions":dict(Counter(f"{t}→{p}" for t,p in zip(truth,actual,strict=True) if t!=p).most_common(20))}


def group_selection(records, groups, roboflow, profiles, hog, params):
    fit, check = next(GroupShuffleSplit(n_splits=1,test_size=.26,random_state=SEED).split(records,groups=groups))
    models, training, _ = train_variants([records[i] for i in fit],roboflow,profiles,hog,params)
    check_set = [(records[i].label,records[i].image) for i in check]
    truth = [c for c,_ in check_set]
    raw, _ = matrices(check_set,hog)
    norm, _ = matrices([(c,canonical(im)) for c,im in check_set],hog)
    metrics = {name:classifier_metrics(predict(model,VALID_CLASSES,raw if EXPERIMENTS[name][0]=="raw" else norm),truth)
               for name,model in models.items()}
    selected = max((name for name in EXPERIMENTS if name.startswith("acquisition")),
                   key=lambda name:(metrics[name]["macro_f1"], metrics[name]["accuracy"],-training[name]["roboflow"]))
    return selected, {"fit_groups":len(set(np.array(groups)[fit])),"check_groups":len(set(np.array(groups)[check])),
                      "fit_glyphs":len(fit),"check_glyphs":len(check),"metrics":metrics,"training":training}


def collect_evaluation(config, pipeline, excluded, fresh):
    root = resolve_path(config["plate_extraction"]["ground_truth_dir"])
    raw = resolve_path(config["paths"]["raw_images_dir"])
    with (root / "val_plate_references.csv").open(newline="",encoding="utf-8") as handle:
        refs = [r for r in csv.DictReader(handle) if r["status"]=="readable" and r["text"] not in excluded]
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    by_plate = {Path(r["crop_file"]).stem:r for r in meta["splits"]["val"]["plates"]}
    reported, geometry, fresh_oracle = [], [], []
    fresh_map = {r["plate"]:r for r in fresh["plates"]}
    detected = {}
    gallery = []
    for ref in refs + fresh["plates"]:
        row = by_plate[ref["plate"]]
        stem = row["stem"]
        if stem not in detected:
            image = cv2.imread(str(raw / f"{stem}.png"))
            detected[stem] = image, pipeline.detector.detect(image)[0]
        image,detections = detected[stem]
        gt = row["bbox_xyxy"]
        best = max(detections,key=lambda item: compute_iou_xyxy(item["bbox_xyxy"],gt),default=None)
        crop = None
        if best is not None and compute_iou_xyxy(best["bbox_xyxy"],gt)>=config["evaluation"]["iou_match_threshold"]:
            crop,box = crop_plate_from_original(image,best["bbox_xyxy"],pipeline.padding_px,pipeline.min_crop_size)
        segmentation = (segment_plate(crop,pipeline.config) if crop is not None and
                        crop.shape[0]>=pipeline.min_plate_height and crop.shape[1]>=pipeline.min_plate_width else None)
        reported.append((ref,segmentation))
        if ref["plate"] not in fresh_map:
            continue
        width,height = np.subtract(gt[2:],gt[:2])
        ground = cv2.imread(str(root/"val"/(ref["plate"]+".png")),cv2.IMREAD_GRAYSCALE)
        size = np.array(fresh["coordinate_size"])
        native_size = [width,height]
        polygons = local_polygons(ref,size,0,native_size,ground.shape[::-1],native_size)
        crops = manual_crops(ground,ref,polygons)
        fresh_oracle.extend((c,img) for c,img in zip(ref["text"],crops,strict=True) if img is not None)
        if segmentation is None:
            geometry.append(measure(np.float32(polygons),[]))
            gallery.append(f"<article><h2>{ref['plate']} · {escape(ref['text'])}</h2><p>Aucune segmentation YOLO.</p>"
                           +_png_tag(overlay(ground,polygons,255),"Boîtes manuelles")+"</article>")
            continue
        scale = np.diag([crop.shape[1]/segmentation.gray.shape[1],crop.shape[0]/segmentation.gray.shape[0],1.])
        expected = local_polygons(ref,size,np.subtract(gt[:2], box[:2]),crop.shape[:2][::-1],
                                  crop.shape[:2][::-1],native_size)
        actual = project([box_polygon(b) for b in segmentation.char_bboxes],scale)
        quality = measure(np.float32(expected),actual)
        geometry.append(quality)
        visual = overlay(overlay(crop,expected,(40,165,245)),actual,(65,230,65))
        crops_html = "".join(f"<figure>{_png_tag(g,'Glyphe')}</figure>" for g in segmentation.char_images_32)
        gallery.append(f"<article><h2>{ref['plate']} · {escape(ref['text'])}</h2><p>{quality['matches']}/{quality['reference']} "
                       f"appariés · {quality['segments']} boîtes</p>{_png_tag(visual,'Contour manuel et automatique')}"
                       f'<div class="glyphs">{crops_html}</div></article>')
    return reported,summarize(geometry),fresh_oracle,gallery


def gallery_examples(kaggle,robo,style,profile):
    page = [PAGE,"<h2>Comparaison des glyphes d’entraînement</h2>"
                 "<p>Les trois colonnes montrent Kaggle, Roboflow avant adaptation et les mêmes glyphes Roboflow adaptés.</p>"]
    for char in "01IOZ2B8DQ":
        a = [im for c,im in kaggle if c==char]
        b = [im for c,im in robo if c==char]
        rng = np.random.default_rng(SEED+ord(char))
        rows = [[a[i] for i in rng.permutation(len(a))[:6]],[b[i] for i in rng.permutation(len(b))[:6]]]
        rows.append([adapt(im,char,profile,rng,style) for im in rows[1]])
        columns = [f'<section><h3>{name}</h3><div class="glyphs">' +
                   "".join(f"<figure>{_png_tag(im,'Glyphe '+char)}</figure>" for im in images) +
                   "</div></section>" for name,images in zip(("Kaggle","Roboflow","Roboflow adapté"),rows,strict=True)]
        page.append(f'<article><h2>{char}</h2><div class="columns">' + "".join(columns) + "</div></article>")
    return page


def main():
    config = load_config()
    cv2.setNumThreads(1)
    characters = resolve_path(config["paths"]["characters_dir"])
    reports = resolve_path(config["paths"]["reports_dir"])
    root = resolve_path(config["plate_extraction"]["ground_truth_dir"])
    robo_path = resolve_path("data/license-plate-characters.v6i.yolov8")
    fresh = json.loads((characters/"manual_reference_domain_transfer.json").read_text(encoding="utf-8"))
    old_nine = json.loads((characters/"manual_reference_segmentation_holdout.json").read_text(encoding="utf-8"))
    excluded = {r["text"] for r in old_nine["plates"]}
    reserved = {ref["text"] for ref in fresh["plates"]} | {v for r in fresh["plates"] for v in r.get("row_texts",[])}
    if fresh["source_split"]!="val" or reserved&excluded:
        raise ValueError("The confirmation set must be independent of the previous nine.")
    bad_kaggle,bad_robo = known_holdout_matches(characters,robo_path,reserved)
    _,records,groups,_ = real_data(characters,config)
    bad_kaggle_groups = {g for row,g in zip(records,groups,strict=True) if row.plate.split("_gt_")[0] in bad_kaggle}
    kept = [(r,g) for r,g in zip(records,groups,strict=True) if g not in bad_kaggle_groups]
    records,groups = map(list,zip(*kept,strict=True))
    robo,manifest,removed = load_export_crops(characters/"roboflow_v6_training_crops.zip",bad_robo)
    model_path = resolve_path(config["knn"]["model_output_path"])
    fingerprint = _model_hash(model_path)
    active = joblib.load(model_path)
    pipeline = PlateRecognitionPipeline(config=config)
    hog = active["hog_params"]
    crops = [root/"train"/(stem+".png") for stem in {r.plate for r in records}]
    native_kaggle = profile_training_plates(crops,pipeline.config)
    native_robo = raw_roboflow_metrics(robo_path,manifest)
    overlap = annotation_overlap(robo_path,manifest)
    comparison = comparable_statistics([(r.label,r.image) for r in records],robo,hog)
    print("Profils d’entraînement mesurés",len(native_kaggle),len(native_robo),flush=True)
    selected,selection = group_selection(records,groups,robo,native_kaggle,hog,active["best_params"])
    print("Variante d’adaptation figée",selected,flush=True)
    models,counts,profiles = train_variants(records,robo,native_kaggle,hog,active["best_params"])
    models["active"] = active["pipeline"]
    rows = [(r.label,r.image) for r in records]
    page = gallery_examples(rows,robo,EXPERIMENTS[selected][0],profiles)

    # Oracle evaluation precedes the automatic pipeline and is never used for the fit.
    oracle = oracle_validation(reports)
    normalize = {k: k!="active" and EXPERIMENTS[k][0]!="raw" for k in models}
    result_oracle = {}
    oracle_x = {b:_features([canonical(g) if b else g for _,g in oracle],hog) for b in (True,False)}
    class_tables = {k:active["classes"] if k=="active" else VALID_CLASSES for k in models}
    for k,model in models.items():
        result_oracle[k] = classifier_metrics(predict(model,class_tables[k],oracle_x[normalize[k]]),[c for c,_ in oracle])
    print("Découpes manuelles évaluées",flush=True)

    all_views,geometry,holdout_glyphs,new_gallery = collect_evaluation(config,pipeline,excluded,fresh)
    page += ["<h2>Nouveau lot de confirmation · anciennes vues non scorées</h2>", *new_gallery]
    (reports/"domain_transfer_gallery.html").write_text("\n".join(page)+"</html>",encoding="utf-8")
    fresh_names = {r["plate"] for r in fresh["plates"]}
    refs = [r for r,_ in all_views]
    historical = [i for i,r in enumerate(refs) if r["plate"] not in fresh_names]
    seq = {b:feature_sequences([[canonical(g) if b else g for g in s.char_images_32] if s else []
                               for _,s in all_views],hog) for b in (True,False)}
    texts = {k:decode(model,class_tables[k],seq[normalize[k]]) for k,model in models.items()}
    results = {k:plate_metrics(text,refs,{"historical":historical})["historical"] for k,text in texts.items()}
    interval = paired_cer_interval([texts["active"][i] for i in historical],[texts[selected][i] for i in historical],
                                  [refs[i] for i in historical],SEED)
    new_oracle = {}
    for b in (True,False):
        x = _features([canonical(g) if b else g for _,g in holdout_glyphs],hog)
        for k,model in models.items():
            if normalize[k]==b:
                new_oracle[k] = classifier_metrics(predict(model,class_tables[k],x),[c for c,_ in holdout_glyphs])
    native = profiles[0]
    payload = {
        "selected_train_only":selected, "training_selection":selection,"training_counts":counts,
        "shared_hog":hog, "profiles_train":comparison,
        "native_kaggle":{"source_crops":len(native_kaggle),"glyph_candidates":len(native),"quantiles":quantiles(native),
                         "estimated_polarities":dict(Counter(p["polarity"] for p in native))},
        "native_roboflow":{"source_crops":len(native_robo),"quantiles":quantiles(native_robo),
                           "estimated_polarities":dict(Counter(p["polarity"] for p in native_robo)),
                           "annotation_box_overlap":overlap},
        "quarantine":{"kaggle_source_groups":len(bad_kaggle_groups),"roboflow_characters":removed},
        "historical_manual_oracle":result_oracle,"fresh_manual_oracle":new_oracle,
        "historical_grouped_end_to_end":results,"historical_mean_group_cer_delta_ci95":interval,
        "new_geometry":geometry,
        "per_image":[{"plate":r["plate"],"text":r["text"],"scope":r.get("scope","historical"),
                      "segmented":s is not None,"predictions":{k:t[i] for k,t in texts.items()}}
                     for i,(r,s) in enumerate(all_views)],
        "excluded_previous_nine":sorted(excluded),"active_sha256":fingerprint,"activated":False,
    }
    if _model_hash(model_path)!=fingerprint:
        raise RuntimeError("Active model changed during the experiment.")
    (reports/"domain_transfer_evaluation.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),
                                                          encoding="utf-8")
    print(json.dumps({"selected":selected,"oracle":result_oracle[selected],"end_to_end":results[selected]},
                     ensure_ascii=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
