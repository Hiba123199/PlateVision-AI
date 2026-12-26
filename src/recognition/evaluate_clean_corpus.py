"""Build a quality-controlled joint glyph corpus and compare one fixed K-NN candidate."""

from collections import Counter, defaultdict
import csv
from html import escape
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from src.recognition.audit_received_archive import oracle_validation
from src.recognition.clean_glyph_corpus import balanced, flag_label_disagreements, read_plate, recover
from src.recognition.domain_glyphs import measures
from src.recognition.evaluate_domain_transfer import classifier_metrics, collect_evaluation, known_holdout_matches
from src.recognition.evaluate_roboflow import decode, feature_sequences, matrices, predict
from src.recognition.pipeline import PlateRecognitionPipeline
from src.recognition.run_coverage import paired_cer_interval
from src.recognition.run_diagnostic import _png_tag
from src.recognition.run_synthetic import plate_metrics, real_data
from src.recognition.train_knn import build_knn_pipeline
from src.recognition.validation_optimizer import _features, _model_hash
from src.segmentation.char_labeler import VALID_CLASSES
from src.segmentation.evaluate_layout import PAGE
from src.utils import load_config, resolve_path


def _decode_png(data):
    image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Invalid archive glyph.")
    return image


def load_candidates(root, path, excluded):
    samples, audit = [], []
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        grouped = defaultdict(list)
        for entry in manifest["samples"]:
            grouped[entry["source"]].append(entry)
        for index,(source,entries) in enumerate(grouped.items(),1):
            gray,annotations = read_plate(root,source,manifest["width_to_height"])
            for entry in entries:
                label = entry["file"].split("/")[0]
                image,status,metrics = recover(gray,annotations,entry["normalized_xyxy"],label,VALID_CLASSES.index(label))
                if entry["source_group"] in excluded:
                    image,status = None,"validation_identity_quarantine"
                audit_row = {**entry,**metrics,"class":label,"geometry_status":status,"decision":status,"selected":False}
                audit.append(audit_row)
                if image is not None:
                    samples.append({"id":entry["file"],"class":label,"dataset":"Roboflow",
                                    "source":source,"group":"R/"+entry["source_group"],"image":image,
                                    "quality":metrics["score"],"audit":audit_row})
            if index%650==0:
                print(f"Sources Roboflow contrôlées : {index}/{len(grouped)}",flush=True)
    return samples,audit


def kaggle_screen(records,groups,excluded):
    eligible,rejected = [],Counter()
    for row,group in zip(records,groups,strict=True):
        if group in excluded:
            rejected["validation_identity_quarantine"]+=1
            continue
        metric = measures(row.image)
        if metric is None or metric["ink_height"]<13 or metric["contrast"]<28 or metric["aspect"]>1.4:
            rejected["implausible_ink_support"]+=1
            continue
        verified = "_coverage_" in row.path.name or "_manual_" in row.path.name
        eligible.append({"id":row.path.name,"class":row.label,"dataset":"Kaggle","source":row.path.name,
                         "group":f"K/{group}","image":row.image,"audit":None,
                         "quality":float(verified)+.004*metric["edge_gradient"]})
    return eligible,rejected


def quarantine(items,hog):
    all_labels = defaultdict(set)
    for r in items:
        all_labels[r["image"].tobytes()].add(r["class"])
    available = []
    rejects = Counter()
    for r in items:
        if len(all_labels[r["image"].tobytes()])!=1:
            rejects[r["dataset"],"exact_label_conflict"]+=1
            if r["audit"] is not None:
                r["audit"]["decision"]="exact_label_conflict"
            continue
        available.append(r)
    flags = flag_label_disagreements(available,hog,VALID_CLASSES)
    approved = []
    for i,r in enumerate(available):
        if i not in flags:
            approved.append(r)
        else:
            rejects[r["dataset"],"strong_label_disagreement"]+=1
            if r["audit"] is not None:
                r["audit"].update(flags[i],decision="strong_label_disagreement")
    return approved,{f"{a}/{b}":v for (a,b),v in rejects.items()}


def write_dataset(characters,reports,selected,audit):
    classes = defaultdict(list)
    for item in selected:
        classes[item["class"]].append(item)
        if item["audit"] is not None:
            item["audit"]["selected"]=True
    entries = []
    dest = characters/"clean_joint_training_crops.zip"
    with ZipFile(dest,"w",ZIP_DEFLATED) as archive:
        for label,items in sorted(classes.items()):
            for i,item in enumerate(items,1):
                name = f"{label}/{i:03d}.png"
                ok,image = cv2.imencode(".png",item["image"])
                if not ok:
                    raise ValueError(f"Cannot encode glyph: {name}")
                archive.writestr(name,image.tobytes())
                entries.append({"file":name, "dataset":item["dataset"], "source":item["source"],
                                "group":item["group"], "id":item["id"],
                                "geometry":item["audit"] if item["audit"] is not None else None})
        archive.writestr("manifest.json",json.dumps(entries,ensure_ascii=False))
    with (reports/"clean_roboflow_glyph_audit.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=sorted({k for row in audit for k in row}))
        writer.writeheader()
        writer.writerows(audit)
    return classes


def gallery(classes,audit,characters,reports):
    page = [PAGE,"<h2>Corpus combiné nettoyé</h2>",
            "<p>Tous les glyphes retenus sont affichés par classe. R indique Roboflow et K Kaggle. "
            "Les exemples rejetés sont présentés sous les glyphes retenus.</p>",
            " ".join(f'<a href="#label-{c}">{c}</a>' for c in VALID_CLASSES)]
    grouped = defaultdict(list)
    for row in audit:
        if not row["selected"] and row["decision"] not in ("kept","recovered"):
            grouped[row["class"]].append(row)
    with ZipFile(characters/"roboflow_v6_training_crops.zip") as archive:
        for label in VALID_CLASSES:
            records = classes[label]
            accepted = []
            for item in records:
                tooltip = escape(f'{item["dataset"]} · {item["source"]} · {item["id"]}',quote=True)
                letter = item["dataset"][0]
                status = item["audit"]["geometry_status"] if item["audit"] else ""
                accepted.append(f'<figure title="{tooltip}">{_png_tag(item["image"],label)}'
                                f'<figcaption>{letter}{"*" if status=="recovered" else ""}</figcaption></figure>')
            n = Counter(item["dataset"] for item in records)
            page.append(f'<article id="label-{label}"><h2>{label} · {n["Kaggle"]} K + {n["Roboflow"]} R</h2>'
                        f'<div class="glyphs">{"".join(accepted)}</div>')
            rejected = []
            groups = defaultdict(list)
            for row in grouped[label]:
                groups[row["decision"]].append(row)
            for reason,pool in sorted(groups.items()):
                for row in sorted(pool,key=lambda entry:-entry.get("box_overlap",0.0))[:3]:
                    img = _decode_png(archive.read(row["file"]))
                    rejected.append(f'<figure title="{escape(row["source"],quote=True)}">{_png_tag(img,label)}'
                                    f'<figcaption>{escape(reason)}</figcaption></figure>')
            page.append(f'<details><summary>Exemples écartés ({len(grouped[label])} au total)</summary>'
                        f'<div class="glyphs">{"".join(rejected)}</div></details></article>')
    (reports/"clean_glyph_gallery.html").write_text("\n".join(page)+"</html>",encoding="utf-8")


def main():
    config = load_config()
    cv2.setNumThreads(1)
    reports = resolve_path(config["paths"]["reports_dir"])
    characters = resolve_path(config["paths"]["characters_dir"])
    root = resolve_path("data/license-plate-characters.v6i.yolov8")
    active_file = resolve_path(config["knn"]["model_output_path"])
    hash_before = _model_hash(active_file)
    active = joblib.load(active_file)
    hog = active["hog_params"]
    variants = json.loads((characters/"manual_reference_domain_transfer.json").read_text(encoding="utf-8"))
    old_holdout = json.loads((characters/"manual_reference_segmentation_holdout.json").read_text(encoding="utf-8"))
    excluded_texts = {r["text"] for r in variants["plates"]}|{t for r in variants["plates"] for t in r.get("row_texts",[])}
    current_quarantine,robo_quarantine = known_holdout_matches(characters,root,excluded_texts)
    old,records,groups,old_val = real_data(characters,config)
    bad_groups = {g for r,g in zip(records,groups,strict=True) if r.plate.split("_gt_")[0] in current_quarantine}
    kaggle,reasons = kaggle_screen(records,groups,bad_groups)
    robo,ledger = load_candidates(root,characters/"roboflow_v6_training_crops.zip",robo_quarantine)
    if len(ledger)!=9382:
        raise ValueError(f"Unexpected audit coverage: {len(ledger)}")
    print("Contrôle géométrique",dict(Counter(r["geometry_status"] for r in ledger)),flush=True)
    approved,quarantined = quarantine(kaggle+robo,hog)
    manual = json.loads((characters/"clean_roboflow_manual_checks.json").read_text(encoding="utf-8"))
    for row in ledger:
        if row["file"] in manual:
            row.update({"manual_"+key: value for key,value in manual[row["file"]].items()})
    selected = balanced(approved)
    counts = {c:Counter(r["dataset"] for r in selected if r["class"]==c) for c in VALID_CLASSES}
    if any(not n for n in counts.values()):
        raise ValueError("A class is missing after the quality checks.")
    classes = write_dataset(characters,reports,selected,ledger)
    gallery(classes,ledger,characters,reports)
    print("Corpus propre",len(selected),dict(Counter(r["dataset"] for r in selected)),flush=True)
    matrices_x, labels = matrices([(r["class"],r["image"]) for r in selected],hog)
    model = build_knn_pipeline(**active["best_params"])
    model.fit(matrices_x,labels)
    models = {"active":(active["pipeline"],active["classes"]),"clean":(model,VALID_CLASSES)}
    oracle = oracle_validation(reports)
    classification = {}
    for partition,glyphs in (("historical_manual",oracle),("historical_character_split",old_val)):
        labels = [c for c,_ in glyphs]
        x = _features([image for _,image in glyphs],hog)
        classification[partition] = {name:classifier_metrics(predict(item,labels_map,x),labels)
                                     for name,(item,labels_map) in models.items()}
    print("Classement manuel terminé",classification["historical_manual"]["clean"]["correct"],flush=True)
    pipeline = PlateRecognitionPipeline(config=config)
    excluded = {r["text"] for r in old_holdout["plates"]}
    observed, geometry, previous_extra, examples = collect_evaluation(config,pipeline,excluded,variants)
    refs = [r for r,_ in observed]
    historical = [i for i,r in enumerate(refs) if "scope" not in r]
    x = feature_sequences([s.char_images_32 if s else [] for _,s in observed],hog)
    text = {key:decode(item,labels_map,x) for key,(item,labels_map) in models.items()}
    scores = {name:plate_metrics(values,refs,{"historical":historical})["historical"] for name,values in text.items()}
    delta = paired_cer_interval([text["active"][i] for i in historical],[text["clean"][i] for i in historical],
                                [refs[i] for i in historical],42)
    x_extra = _features([img for _,img in previous_extra],hog)
    more_oracle = {key:classifier_metrics(predict(item,labels_map,x_extra),[c for c,_ in previous_extra])
                   for key,(item,labels_map) in models.items()}
    (reports/"clean_corpus_segmentation.html").write_text(PAGE+"\n"+"\n".join(examples)+"</html>",encoding="utf-8")
    payload = {
        "audited_roboflow":len(ledger),"roboflow_geometry":dict(Counter(r["geometry_status"] for r in ledger)),
        "roboflow_after_all_checks":dict(Counter(r["decision"] for r in ledger)),
        "initial_kaggle_crops":len(old),"kaggle_eligible":len(kaggle),"kaggle_geometry_rejections":dict(reasons),
        "cross_label_quarantine":quarantined,"balanced_counts":{c:dict(n) for c,n in counts.items()},
        "training_count":len(selected),"training_model_parameters":active["best_params"],
        "classification":classification,"previous_diagnostic_manual":more_oracle,
        "historical_end_to_end":scores,"mean_group_cer_delta_ci95":delta,"previous_diagnostic_geometry":geometry,
        "per_image":[{"plate":r["plate"],"text":r["text"],"scope":r.get("scope","historical"),
                      "has_segmentation":s is not None,"predictions":{k:v[i] for k,v in text.items()}}
                     for i,(r,s) in enumerate(observed)],
        "excluded_previous_nine":sorted(excluded),"active_sha256":hash_before,"activated":False,
    }
    if _model_hash(active_file)!=hash_before:
        raise RuntimeError("Active model changed during evaluation.")
    (reports/"clean_corpus_evaluation.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"audit":payload["roboflow_after_all_checks"],"counts":len(selected),
                      "oracle":classification["historical_manual"],"plates":scores},ensure_ascii=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
