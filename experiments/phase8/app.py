"""PlateVision AI — local Streamlit interface for the active recognition pipeline."""

from __future__ import annotations

import base64
import json
import logging
import sys
from html import escape
from pathlib import Path
from threading import Lock

import cv2
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) != sys.path[0]:
    sys.path.insert(0, str(ROOT))

from app.presentation import (
    PLATE_STATUS,
    annotate_contours,
    annotate_detections,
    decode_image,
    png_bytes,
    result_json,
    result_zip,
)
from app.analysis import (
    ENGINE_LABELS, MODE_LABELS, UNCERTAINTY, VIEW_LABELS,
    AppPlate, AppRecognition, AppResult,
)
from src.recognition.hog_features import extract_hog_features


DEMO_PATH = ROOT / "data/raw/images/Cars340.png"
HERO_PATH = ROOT / "data/raw/images/Cars192.png"
EVALUATION = ROOT / "results/evaluation"
FIGURES = ROOT / "results/figures"
VALIDATION = ROOT / "results/reports/pre_phase8_recognition_optimization.json"
OCR_REPORT = ROOT / "results/reports/plate_ocr_evaluation.json"
LOGGER = logging.getLogger(__name__)

st.set_page_config(page_title="PlateVision AI", page_icon=":material/center_focus_strong:", layout="wide")


@st.cache_resource
def active_pipeline() -> tuple[AppRecognition, Lock]:
    return AppRecognition(), Lock()


@st.cache_data(max_entries=8)
def load_report(path: Path, modified_ns: int) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def percent(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}".replace(".", ",") + " %"


def milliseconds(value: float) -> str:
    return f"{value:.1f}".replace(".", ",") + " ms"


def image_view(image, name: str, caption: str | None = None) -> None:
    if image.ndim == 2:
        st.image(image, caption=caption, alt=name, width="stretch")
    else:
        st.image(image, caption=caption, alt=name, channels="BGR", width="stretch")


def hero() -> None:
    photo = ""
    if HERO_PATH.is_file():
        encoded = base64.b64encode(HERO_PATH.read_bytes()).decode("ascii")
        photo = f'<img src="data:image/png;base64,{encoded}" alt="">'
    st.html(f"""
    <section class="pv-hero">
      <div class="pv-hero-copy">
        <h1>Analyse de plaques d’immatriculation</h1>
        <p class="pv-intro">Importez une photo pour localiser les plaques et examiner leur lecture.</p>
      </div>
      <div class="pv-hero-art" aria-hidden="true">
        {photo}
        <span class="pv-scan-box"></span>
        <span class="pv-scan-line"></span>
      </div>
    </section>
    """)


def pipeline_overview(mode: str) -> None:
    if mode == "knn":
        steps = [("YOLOv8-nano", "Localiser la plaque"), ("OpenCV", "Isoler les caractères"),
                 ("HOG", "Décrire les orientations"), ("K-NN", "Prédire la lecture")]
    else:
        steps = [("YOLOv8-nano", "Extraire la plaque dans la photo"), ("OpenCV", "Préparer deux vues"),
                 ("PaddleOCR", "Lire les lignes"), ("Vérification", "Contrôler l’accord et les scores")]
    items = "".join(f"<li><strong>{name}</strong><span>{detail}</span></li>" for name, detail in steps)
    st.html(f"""
    <section class="pv-pipeline" aria-labelledby="pv-pipeline-title">
      <h2 id="pv-pipeline-title">Étapes du pipeline</h2>
      <ol>{items}</ol>
    </section>
    """)


def clear_analysis() -> None:
    st.session_state.pop("analysis", None)
    st.session_state.pop("selected_plate", None)


def capture_upload() -> None:
    revision = st.session_state.upload_revision
    uploaded = st.session_state.get(f"vehicle_upload_{revision}")
    st.session_state.uploaded_vehicle = (uploaded.name, uploaded.getvalue()) if uploaded is not None else None
    clear_analysis()


def clear_upload() -> None:
    st.session_state.upload_revision += 1
    st.session_state.uploaded_vehicle = None
    clear_analysis()


def run_analysis(name, image, mode: str) -> None:
    clear_analysis()
    try:
        with st.spinner("Détection et lecture des plaques…"):
            pipeline, lock = active_pipeline()
            with lock:
                result = pipeline.predict(image, mode)
            annotated = annotate_detections(image, result.plates)
            st.session_state.analysis = {
                "result": result,
                "mode": mode,
                "hog_params": pipeline.hog_params,
                "annotated": annotated,
                "png": png_bytes(annotated),
                "json": result_json(name, result),
            }
    except Exception as exc:
        LOGGER.exception("Échec de l’analyse PlateVision")
        st.error("L’analyse a échoué. Vérifiez que les modèles actifs sont disponibles et réessayez.")
        with st.expander("Détail de l’erreur"):
            st.text(str(exc))


def select_plate(result):
    with st.container(key="prediction_panel"):
        if not result.plates:
            st.info("Aucune plaque détectée dans cette image.")
            return None

        index = 0
        if len(result.plates) > 1:
            index = st.selectbox(
                "Plaque à examiner", options=range(len(result.plates)), key="selected_plate",
                format_func=lambda i: f"P{result.plates[i].plate_index + 1:02d} · "
                                      f"{percent(result.plates[i].detection_confidence, 1)} YOLO",
            )
        plate = result.plates[index]
        if isinstance(plate, AppPlate):
            reading = plate.ocr_results["paddleocr"].decision
            st.markdown("**Immatriculation · PaddleOCR**")
            if reading.prediction:
                st.html(f'<div class="pv-plate-number">{escape(reading.prediction)}</div>')
            if reading.published:
                st.success("Lecture acceptée selon les critères OCR.")
            else:
                st.warning("Lecture à vérifier", icon=":material/visibility:")
                st.caption(" · ".join(UNCERTAINTY[reason] for reason in reading.reasons))
            st.caption(f"Plaque P{plate.plate_index + 1:02d} · Confiance YOLO {percent(plate.detection_confidence, 1)}")
            st.caption(f"Score OCR {percent(reading.score, 1)} · Inférence OCR {milliseconds(plate.recognition_ms)}")
            return plate
        st.markdown("**Prédiction K-NN**")
        if plate.plate_text:
            st.html(f'<div class="pv-plate-number">{escape(plate.plate_text)}</div>')
            st.caption("Lecture à vérifier sur l’image.")
        else:
            st.warning(PLATE_STATUS[plate.status])
        st.caption(f"Plaque P{plate.plate_index + 1:02d} · Confiance YOLO "
                   f"{percent(plate.detection_confidence, 1)}")
        st.caption(f"Segmentation {milliseconds(plate.segmentation_ms)} · "
                   f"HOG + K-NN {milliseconds(plate.recognition_ms)}")
        return plate


def image_tile(image, caption: str, description: str = "") -> str:
    source = base64.b64encode(png_bytes(image)).decode("ascii")
    return (f'<figure><img src="data:image/png;base64,{source}" alt="{escape(description)}">'
            f'<figcaption>{escape(caption)}</figcaption></figure>')


def ocr_details(plate: AppPlate) -> None:
    st.subheader("Vues de la plaque")
    steps = [("Plaque extraite", plate.crop_bgr)]
    for name, view in plate.prepared_views.items():
        if view is None:
            continue
        steps.append((VIEW_LABELS[name], view.image))
        if len(view.lines) > 1:
            steps.extend((f"Ligne {i}", line) for i, line in enumerate(view.lines, 1))
    tiles = "".join(image_tile(image, caption, caption) for caption, image in steps if image is not None)
    if tiles:
        st.html(f'<div class="pv-process-grid">{tiles}</div>')
        st.caption(f"Extrait de {plate.crop_size[0]} × {plate.crop_size[1]} px · "
                   f"Coordonnées dans l’image {plate.bbox_xyxy}")
    else:
        st.caption("Aucun extrait disponible.")
    view = plate.prepared_views.get("opencv")
    if view is not None:
        geometry = {"aucun": "sans redressement", "rotation": "rotation corrigée",
                    "perspective": "perspective corrigée"}[view.rectification]
        st.caption(f"Vue OpenCV · {geometry} · {len(view.lines)} ligne(s)")


def ocr_evidence(plate: AppPlate) -> None:
    st.subheader("Lectures des deux vues")
    for name, view in plate.ocr_results["paddleocr"].views.items():
        text = " / ".join(line.strip() for line in view.raw_lines if line.strip()) or "Aucune lecture"
        st.markdown(f"**{VIEW_LABELS[name]}**")
        st.text(text)
        st.caption(f"Score OCR {percent(view.confidence, 1)} · {milliseconds(view.cpu_ms)}")


def compare_engines(plate: AppPlate, errors: dict[str, str]) -> None:
    st.subheader("Comparaison des moteurs")
    rows = []
    for name, reading in plate.ocr_results.items():
        gate = reading.decision
        rows.append({"Moteur": ENGINE_LABELS[name], "Prédiction": gate.prediction or "—",
                     "Statut": "Acceptée" if gate.published else "À vérifier",
                     "Score OCR": percent(gate.score, 1), "Temps de lecture": milliseconds(reading.inference_ms)})
    if plate.experimental_knn is not None:
        knn = plate.experimental_knn
        rows.append({"Moteur": ENGINE_LABELS["knn"], "Prédiction": knn.plate_text or "—",
                     "Statut": "Expérimental" if knn.plate_text else PLATE_STATUS[knn.status],
                     "Score OCR": "—", "Temps de lecture": milliseconds(knn.segmentation_ms + knn.recognition_ms)})
    st.dataframe(rows, hide_index=True, width="stretch", alt="Comparaison de PaddleOCR, EasyOCR et HOG avec K-NN")
    st.caption("La détection et le crop sont partagés. Les temps OCR incluent les deux vues.")
    if errors:
        with st.expander("Moteurs indisponibles"):
            for name, error in errors.items():
                st.text(f"{ENGINE_LABELS[name]} · {error}")


def preprocessing_grid(plate) -> None:
    seg = plate.segmentation_result
    steps = []
    if plate.crop_bgr is not None:
        steps.append(("Plaque extraite", plate.crop_bgr))
    if seg is not None:
        steps.extend([
            ("Niveaux de gris", seg.gray),
            ("Débruitage", seg.denoised),
            ("Binarisation", seg.binary),
            ("Morphologie", seg.morphed),
            ("Contours numérotés", annotate_contours(seg)),
        ])
    st.subheader("Prétraitement OpenCV")
    if steps:
        tiles = "".join(image_tile(image, caption) for caption, image in steps)
        st.html(f'<div class="pv-process-grid">{tiles}</div>')
    else:
        st.caption("Aucun extrait disponible.")
    if plate.crop_bgr is not None:
        st.caption(f"Extrait de {plate.crop_size[0]} × {plate.crop_size[1]} px · "
                   f"Coordonnées dans l’image {plate.bbox_xyxy}")
    if seg is not None:
        methods = {
            "otsu": "Otsu", "adaptive": "adaptatif", "adaptive_fine": "adaptatif fin",
            "fallback_blackhat": "chapeau noir", "fallback_tophat": "chapeau blanc",
            "fallback_adap13": "adaptatif local", "fallback_adap13_inv": "adaptatif local inversé",
        }
        stages = {
            "primary": "segmentation principale",
            "fallback_trimmed_erosion": "repli par érosion",
            "fallback_projection": "repli par projection",
        }
        method, separator, _ = seg.method.partition("_opened")
        threshold = methods.get(method, method) + (" avec ouverture" if separator else "")
        polarity = "sombre sur clair" if seg.polarity == "dark_on_light" else "clair sur sombre"
        st.caption(f"Seuil {threshold} · {stages.get(seg.segmentation_stage, seg.segmentation_stage)} · {polarity}")


def hog_panel(plate, hog_params) -> None:
    st.subheader("Descripteurs HOG")
    segmentation = plate.segmentation_result
    glyphs = segmentation.char_images_32 if segmentation is not None else []
    if not glyphs:
        st.caption("Aucun caractère segmenté à visualiser.")
        return

    labels = [
        f"{i + 1:02d} · {plate.characters[i].char}" if i < len(plate.characters) else f"{i + 1:02d}"
        for i in range(len(glyphs))
    ]
    tiles = "".join(image_tile(glyph, label) for glyph, label in zip(glyphs, labels, strict=True))
    st.html(f'<div class="pv-glyph-strip" aria-label="Caractères segmentés">{tiles}</div>')
    index = st.selectbox("Caractère à examiner", range(len(glyphs)), format_func=labels.__getitem__,
                         key=f"hog_glyph_{plate.plate_index}")
    if hog_params is None:
        hog_params = active_pipeline()[0].hog_params
    vector, gradients = extract_hog_features(glyphs[index], hog_cfg=hog_params, visualize=True)
    contrast = cv2.normalize(gradients, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    gradient_map = cv2.applyColorMap(contrast, cv2.COLORMAP_VIRIDIS)
    pair = image_tile(glyphs[index], "Caractère normalisé") + image_tile(
        gradient_map, "Orientations des gradients", "Traits dont la direction et l’intensité représentent les gradients locaux."
    )
    st.html(f'<div class="pv-hog-grid">{pair}</div>')
    st.caption(f"{vector.size} composantes · Intensité des orientations calculées sur ce caractère.")


def analysis_results(analysis: dict, plate) -> None:
    result = analysis["result"]
    modern = isinstance(result, AppResult)
    with st.container(key="results_area"):
        stats, exports = st.columns([6, 5], gap="small", vertical_alignment="center")
        with stats:
            with st.container(key="kpi_grid"):
                columns = st.columns(3, gap="small")
                columns[0].metric("Plaques détectées", len(result.plates), border=True)
                if modern:
                    columns[1].metric("Lectures acceptées",
                                      sum(p.status == "lecture_proposee" for p in result.plates), border=True)
                else:
                    columns[1].metric("Prédictions disponibles", sum(bool(p.plate_text) for p in result.plates), border=True)
                columns[2].metric("Temps total CPU", milliseconds(result.timing_ms["total_ms"]), border=True)
        with exports:
            with st.container(horizontal=True, wrap=True, key="export_buttons"):
                st.download_button("Résultats JSON", data=analysis["json"], file_name="platevision-resultats.json",
                                   mime="application/json", icon=":material/download:", on_click="ignore")
                st.download_button("Image annotée", data=analysis["png"], file_name="platevision-annote.png",
                                   mime="image/png", icon=":material/image:", on_click="ignore")
                st.download_button("Dossier ZIP", data=lambda: result_zip(analysis["json"], analysis["png"], result),
                                   file_name="platevision-analyse.zip", mime="application/zip",
                                   icon=":material/folder_zip:", on_click="ignore")
        stage = "Prétraitement" if modern else "Segmentation"
        stage_key = "preprocess_ms" if modern else "segmentation_ms"
        engine = "PaddleOCR" if modern else "HOG + K-NN"
        st.caption(f"Détection YOLO {milliseconds(result.timing_ms['detection_ms'])} · "
                   f"Extraction {milliseconds(result.timing_ms['extraction_ms'])} · "
                   f"{stage} {milliseconds(result.timing_ms[stage_key])} · "
                   f"{engine} {milliseconds(result.timing_ms['recognition_ms'])}")
        if plate is None:
            return
        with st.container(border=True, key="plate_detail"):
            preprocessing, features = st.columns([7, 5], gap="medium")
            with preprocessing:
                if isinstance(plate, AppPlate):
                    ocr_details(plate)
                else:
                    preprocessing_grid(plate)
            with features:
                if isinstance(plate, AppPlate):
                    ocr_evidence(plate)
                else:
                    hog_panel(plate, analysis.get("hog_params"))
            if modern and result.mode == "comparison":
                compare_engines(plate, result.engine_errors)


def analysis_page() -> None:
    hero()
    st.session_state.setdefault("upload_revision", 0)
    st.session_state.setdefault("uploaded_vehicle", None)
    left, right = st.columns([3, 8], gap="small")
    with left:
        with st.container(border=True, key="source_panel"):
            st.subheader("Image à analyser")
            st.file_uploader("Importer une image de véhicule", type=["png", "jpg", "jpeg", "bmp", "webp"],
                             label_visibility="collapsed", on_change=capture_upload,
                             key=f"vehicle_upload_{st.session_state.upload_revision}")
            source = st.session_state.uploaded_vehicle
            content = source[1] if source else DEMO_PATH.read_bytes() if DEMO_PATH.is_file() else None
            image = decode_image(content) if content is not None else None
            name = source[0] if source else DEMO_PATH.name
            if source and image is None:
                st.error("Le fichier importé est illisible. Sélectionnez une autre image.")
            mode = st.selectbox("Mode de reconnaissance", tuple(MODE_LABELS), format_func=MODE_LABELS.__getitem__,
                                key="analysis_mode", on_change=clear_analysis)
            if st.button("Analyser l’image" if source else "Analyser l’exemple", key="analyze", type="primary",
                         icon=":material/center_focus_strong:", width="stretch", disabled=image is None):
                run_analysis(name, image, mode)
            if source:
                st.button("Revenir à l’exemple", key="clear_source", on_click=clear_upload, type="tertiary")
            pipeline_overview(mode)
    analysis = st.session_state.get("analysis")
    if analysis is not None and analysis.get("mode", mode) != mode:
        clear_analysis()
        analysis = None
    plate = None
    with right:
        with st.container(border=True, key="image_panel"):
            st.subheader("Vue du véhicule")
            if image is None:
                st.info("Importez une image pour afficher l’aperçu.")
            else:
                if analysis is None:
                    image_view(image, "Image originale du véhicule")
                else:
                    vehicle, prediction = st.columns([7, 4], gap="small", vertical_alignment="center")
                    with vehicle:
                        annotated_tab, source_tab = st.tabs(["Détections", "Original"], key="image_views")
                        with annotated_tab:
                            image_view(analysis["annotated"], "Véhicule avec boîtes et scores YOLO")
                        with source_tab:
                            image_view(image, "Image originale du véhicule")
                    with prediction:
                        plate = select_plate(analysis["result"])
                st.caption(f"{name} · {image.shape[1]} × {image.shape[0]} px")
    if analysis is not None:
        analysis_results(analysis, plate)


def show_figure(path: Path, label: str) -> None:
    if path.is_file():
        with st.container(key="evaluation_figure"):
            st.image(str(path), alt=label, caption=label, width="stretch")
    else:
        st.info(f"Graphique indisponible — {label}.")


def performance_page() -> None:
    st.title("Performances mesurées")
    try:
        ocr = load_report(OCR_REPORT, OCR_REPORT.stat().st_mtime_ns)
        selected = ocr["settings"]["paddleocr"]
        confirmation = ocr["scores"]["paddleocr"][selected["mode"]]["confirmation"]
        guarded = selected["uncertainty"]["confirmation"]
        duration = ocr["timings"]["paddleocr"]["two_views_total"]["p50_ms"]
    except (OSError, ValueError, KeyError):
        st.info("Le rapport PaddleOCR n’est pas disponible.")
    else:
        st.caption(f"PaddleOCR · validation Kaggle · {confirmation['registrations']} immatriculations distinctes de la calibration")
        first, second, third = st.columns(3, gap="small")
        first.metric("Lectures exactes avant filtre", f"{confirmation['exact']}/{confirmation['plates']}", border=True)
        second.metric("Lectures acceptées et exactes", f"{guarded['correct']}/{guarded['accepted']}", border=True)
        third.metric("Temps CPU médian", milliseconds(duration), border=True)
        st.caption(f"CER {percent(confirmation['cer'], 1)} · "
                   f"{guarded['views'] - guarded['accepted']} lectures à vérifier sur {guarded['views']} vues.")
    st.subheader("Évaluation historique HOG + K-NN")
    st.caption("Rapport sauvegardé de phase 7.")
    path = EVALUATION / "global_evaluation_summary.json"
    try:
        summary = load_report(path, path.stat().st_mtime_ns)
        scope = summary["evaluation_scope"]
        detection = summary["detection_yolov8n"]["ultralytics_test"]
        chars = summary["character_recognition_knn"]
        reading = summary["end_to_end_recognition"]
        timing = summary["cpu_timing_ms"]
    except (OSError, ValueError, KeyError):
        st.warning("Le rapport d’évaluation globale n’est pas disponible.")
        return

    st.markdown(f"**Jeu de test indépendant** · {scope['num_images']} images · "
                f"{scope['total_gt_plates']} plaques annotées, dont {scope['readable_gt_plates']} lisibles")
    m1, m2, m3 = st.columns(3, gap="small")
    m1.metric("Détection · mAP@50", percent(detection["mAP50"]), border=True)
    m2.metric("Exactitude K-NN · caractères", percent(chars["accuracy"]), border=True,
              help=f"Mesurée sur {chars['num_samples']} caractères déjà segmentés.")
    m3.metric("Exactitude · plaques entières", percent(reading["exact_plate_match_rate_detected"]), border=True,
              help=f"{reading['exact_plate_match_detected']} lecture exacte sur "
                   f"{reading['detected_readable_plates_count']} plaques lisibles détectées.")

    with st.container(border=True, key="performance_context"):
        st.markdown(f"**{reading['exact_plate_match_detected']} / {reading['detected_readable_plates_count']}** plaques "
                    f"lisibles détectées lues à l’identique · **{percent(reading['cer_all_readable_plates']['cer'])}** "
                    f"d’erreur caractère sur l’ensemble des plaques lisibles · "
                    f"**{milliseconds(timing['mean_total_ms'])}** en moyenne sur le CPU de l’évaluation.")
        st.caption("Le CER rapporte les substitutions, suppressions et insertions au nombre de caractères de référence.")

    st.subheader("Graphiques d’évaluation")
    graph = st.segmented_control("Graphique", ["Synthèse", "Cas d’échec", "Détection", "Caractères"],
                                 default="Synthèse", required=True, label_visibility="collapsed", key="graph")
    graphs = {
        "Synthèse": (EVALUATION / "global_performance_summary.png", "Synthèse de l’évaluation globale"),
        "Cas d’échec": (EVALUATION / "failure_cases_analysis.png", "Exemples d’échecs sur le jeu de test"),
        "Détection": (FIGURES / "yolov8_confusion_matrix.png", "Matrice de confusion de la détection YOLOv8-nano"),
        "Caractères": (FIGURES / "knn_confusion_matrix.png", "Matrice de confusion du K-NN sur les caractères"),
    }
    show_figure(*graphs[graph])

    st.subheader("Limites observées")
    conditions = summary.get("failure_and_condition_analysis", {})
    small = conditions.get("small_plates_h_le_25")
    if small:
        st.markdown(f"- Les plaques de hauteur ≤ 25 px ont un CER global de **{percent(small['cer_all'])}** "
                    f"sur {small['count']} plaques lisibles évaluées.")
    st.markdown("- Les bordures, en-têtes et caractères collés peuvent ajouter, fusionner ou couper des segments.\n"
                "- Le K-NN peut confondre des formes proches, notamment 0/D et 8/B.\n"
                "- La confiance affichée par YOLO porte sur la détection de la zone. La lecture K-NN reste une prédiction à vérifier.")
    try:
        review = load_report(VALIDATION, VALIDATION.stat().st_mtime_ns)
        reference = review["baseline_metrics"]["end_to_end"]["all"]
        candidate = review["candidates"][review["winning_profile"]]["metrics"]["end_to_end"]
    except (OSError, ValueError, KeyError):
        return
    with st.expander("Revue de validation avant la phase 8"):
        st.markdown(f"Sur {reference['plates']} images de plaques transcrites, le modèle de référence a produit "
                    f"{reference['exact']} lectures exactes et le candidat comparé en a produit "
                    f"{candidate['all']['exact']}.")
        if not review["model_saved"]:
            check = review["baseline_metrics"]["end_to_end"]["confirmation"]
            after = candidate["confirmation"]
            st.markdown(f"Le candidat n’a pas été activé. La confirmation donne {check['exact']}/{check['plates']} "
                        f"lectures exactes pour la référence et {after['exact']}/{after['plates']} pour le candidat.")


def method_page() -> None:
    st.title("Du véhicule à la prédiction")
    st.caption("Les quatre étapes du pipeline de reconnaissance exécuté sur CPU")
    stages = [
        ("Détecter", "YOLOv8-nano", "Le détecteur localise les zones susceptibles de contenir une plaque. "
         "Chaque boîte est ramenée aux coordonnées de la photo originale et accompagnée d’un score de détection."),
        ("Préparer deux vues", "OpenCV", "Une vue conserve le crop agrandi. Une deuxième corrige la géométrie "
         "lorsque ses bords sont détectables et renforce le contraste."),
        ("Lire les lignes", "PaddleOCR", "Le modèle lit la plaque comme une séquence de caractères. "
         "Le décodage CTC reconstitue le texte des lignes entières."),
        ("Contrôler la lecture", "Vérification", "Les deux vues doivent donner la même chaîne. Les scores OCR "
         "et YOLO ainsi que la longueur de la lecture déterminent le statut affiché."),
    ]
    for row in (stages[:2], stages[2:]):
        for column, (action, technique, detail) in zip(st.columns(2, gap="medium"), row, strict=True):
            with column:
                with st.container(border=True, height="stretch", key=f"method_{technique}"):
                    st.caption(technique)
                    st.subheader(action)
                    st.markdown(detail)
    with st.container(border=True, key="method_note"):
        st.markdown("**Interpréter le résultat**")
        st.markdown("Une lecture acceptée peut encore contenir une erreur. Vérifiez la plaque extraite "
                    "lorsque la lecture est importante.")
        st.caption("EasyOCR et HOG + K-NN restent disponibles en comparaison. Le mode HOG + K-NN "
                   "affiche sa segmentation individuelle et les gradients HOG.")


def main() -> None:
    st.html(ROOT / "app/style.css")
    with st.container(key="topbar"):
        brand, nav = st.columns([4, 7], vertical_alignment="center")
        with brand:
            st.html('<div class="pv-brand"><span class="pv-brand-icon" aria-hidden="true"></span>'
                    '<span>PlateVision <b>AI</b></span></div>')
        with nav:
            page = st.segmented_control("Navigation", ["Analyse", "Performances", "Méthode"], default="Analyse",
                                        label_visibility="collapsed", required=True, key="page")
    {"Analyse": analysis_page, "Performances": performance_page, "Méthode": method_page}[page]()


if __name__ == "__main__":
    main()
