"""PlateVision AI — local Streamlit interface for the active recognition pipeline."""

from __future__ import annotations

import base64
import json
import logging
import sys
from html import escape
from pathlib import Path
from threading import Lock

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) != sys.path[0]:
    sys.path.insert(0, str(ROOT))

from app.presentation import (
    annotate_detections,
    decode_image,
    png_bytes,
    result_json,
    result_zip,
)
from app.analysis import (
    UNCERTAINTY, VIEW_LABELS,
    AppPlate, AppRecognition, AppResult,
)


DEMO_PATH = ROOT / "data/raw/images/Cars340.png"
HERO_PATH = ROOT / "data/raw/images/Cars192.png"
EVALUATION = ROOT / "results/final_evaluation"
FIGURES = ROOT / "results/figures"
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


def pipeline_overview() -> None:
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


def run_analysis(name, image) -> None:
    clear_analysis()
    try:
        with st.spinner("Détection et lecture des plaques…"):
            pipeline, lock = active_pipeline()
            with lock:
                result = pipeline.predict(image, "paddleocr")
            annotated = annotate_detections(image, result.plates)
            st.session_state.analysis = {
                "result": result,
                "annotated": annotated,
                "png": png_bytes(annotated),
                "json": result_json(name, result),
            }
    except Exception as exc:
        LOGGER.exception("Échec de l’analyse PlateVision")
        st.error("L’analyse a échoué. Vérifiez que les modèles actifs sont disponibles et réessayez.")
        with st.expander("Détail de l’erreur"):
            st.text(str(exc))


def select_plate(result: AppResult):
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


def analysis_results(analysis: dict, plate) -> None:
    result = analysis["result"]
    with st.container(key="results_area"):
        stats, exports = st.columns([6, 5], gap="small", vertical_alignment="center")
        with stats:
            with st.container(key="kpi_grid"):
                columns = st.columns(3, gap="small")
                columns[0].metric("Plaques détectées", len(result.plates), border=True)
                columns[1].metric("Lectures acceptées",
                                  sum(p.status == "lecture_proposee" for p in result.plates), border=True)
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
        st.caption(f"Détection YOLO {milliseconds(result.timing_ms['detection_ms'])} · "
                   f"Extraction {milliseconds(result.timing_ms['extraction_ms'])} · "
                   f"Prétraitement {milliseconds(result.timing_ms['preprocess_ms'])} · "
                   f"PaddleOCR {milliseconds(result.timing_ms['recognition_ms'])}")
        if plate is None:
            return
        with st.container(border=True, key="plate_detail"):
            preprocessing, features = st.columns([7, 5], gap="medium")
            with preprocessing:
                ocr_details(plate)
            with features:
                ocr_evidence(plate)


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
            if st.button("Analyser l’image" if source else "Analyser l’exemple", key="analyze", type="primary",
                         icon=":material/center_focus_strong:", width="stretch", disabled=image is None):
                run_analysis(name, image)
            if source:
                st.button("Revenir à l’exemple", key="clear_source", on_click=clear_upload, type="tertiary")
            pipeline_overview()
    analysis = st.session_state.get("analysis")
    if analysis is not None and getattr(analysis["result"], "mode", None) != "paddleocr":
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

    st.subheader("Jeu de test indépendant")
    path = EVALUATION / "results.json"
    try:
        summary = load_report(path, path.stat().st_mtime_ns)
        reading = summary["recognition"]["paddleocr"]
        accepted = reading["acceptance"]
        detection = summary["detection"]
    except (OSError, ValueError, KeyError):
        st.info("Le rapport de test est indisponible.")
        return
    st.caption(f"{summary['images']} images · {summary['reference_plates']} plaques annotées "
               f"dont {summary['readable']} lisibles")
    first, second, third = st.columns(3, gap="small")
    first.metric("Détection · mAP@50", percent(detection["map50"]), border=True)
    second.metric("Lectures exactes", f"{reading['exact']}/{reading['all_readable']}", border=True)
    third.metric("Lectures exactes parmi les acceptées vérifiables",
                 f"{accepted['correct']}/{accepted['accepted']}", border=True)
    with st.container(border=True, key="performance_context"):
        st.markdown(f"**{percent(reading['CER']['cer'])}** d’erreur caractère sur les plaques lisibles.")
        st.caption("Le CER rapporte les substitutions, suppressions et insertions au nombre de caractères de référence.")

    st.subheader("Graphiques d’évaluation")
    graphs = {
        "Détection": (EVALUATION / "figures/detection.png", "Performances de YOLOv8-nano"),
        "Exemples": (EVALUATION / "figures/exemples.png", "Exemples de détection et de lecture PaddleOCR"),
        "Matrice": (FIGURES / "yolov8_confusion_matrix.png", "Matrice de confusion de la détection YOLOv8-nano"),
    }
    graph = st.segmented_control("Graphique", list(graphs), default="Détection", required=True,
                                 label_visibility="collapsed", key="graph")
    show_figure(*graphs[graph])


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
