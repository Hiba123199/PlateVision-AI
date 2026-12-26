"""Phase 8 Streamlit workflows and exported results."""

import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from streamlit.testing.v1 import AppTest

from app.presentation import png_bytes, result_json, result_zip
from src.recognition.pipeline import PipelineResult, PlatePipelineOutput


APP = Path(__file__).resolve().parents[1] / "app/app.py"


def new_app() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=60)


def test_demo_uses_paddleocr_by_default_and_exports_analysis():
    app = new_app().run()
    assert app.selectbox(key="analysis_mode").value == "paddleocr"
    app.button(key="analyze").click().run()

    assert not app.exception
    analysis = app.session_state["analysis"]
    result = analysis["result"]
    assert result.mode == "paddleocr"
    assert result.plates[0].ocr_results["paddleocr"].views.keys() == {"native", "opencv"}
    assert result.plates[0].plate_text
    assert result.plates[0].detection_confidence > 0
    assert [metric.label for metric in app.metric] == [
        "Plaques détectées", "Lectures acceptées", "Temps total CPU"
    ]
    assert len(app.get("download_button")) == 3

    payload = json.loads(analysis["json"])
    assert payload["plates"][0]["engine"] == "paddleocr"
    assert payload["plates"][0]["prediction"] == result.plates[0].plate_text
    assert payload["plates"][0]["accepted_text"] == result.plates[0].ocr_results["paddleocr"].decision.published
    assert "characters" not in payload["plates"][0]
    with ZipFile(BytesIO(result_zip(analysis["json"], analysis["png"], result))) as archive:
        assert archive.testzip() is None
        assert json.loads(archive.read("resultats.json")) == payload
        assert "vehicule-annote.png" in archive.namelist()
        assert "plaque-01/extraction.png" in archive.namelist()
        assert "plaque-01/vue-native.png" in archive.namelist()
        assert "plaque-01/vue-opencv.png" in archive.namelist()
        assert not any("caracteres/" in name for name in archive.namelist())


def test_compare_mode_and_experimental_knn_are_available():
    app = new_app().run()
    app.selectbox(key="analysis_mode").select_index(1).run()
    app.button(key="analyze").click().run()
    assert not app.exception
    analysis = app.session_state["analysis"]
    payload = json.loads(analysis["json"])["plates"][0]
    assert payload["ocr_engines"].keys() == {"paddleocr", "easyocr"}
    assert payload["experimental_knn"]["knn_prediction"]
    assert len(app.dataframe) == 1
    comparison = app.dataframe[0].value
    assert comparison["Moteur"].tolist() == ["PaddleOCR", "EasyOCR", "HOG + K-NN"]
    app.selectbox(key="analysis_mode").select_index(2).run()
    assert "analysis" not in app.session_state
    app.button(key="analyze").click().run()
    assert not app.exception
    analysis = app.session_state["analysis"]
    assert json.loads(analysis["json"])["plates"][0]["characters"]
    result = analysis["result"]
    with ZipFile(BytesIO(result_zip(analysis["json"], analysis["png"], result))) as archive:
        assert "plaque-01/gris.png" in archive.namelist()
        assert "plaque-01/caracteres/01.png" in archive.namelist()


def test_ocr_disagreement_is_visible_and_exports_no_accepted_text():
    app = new_app().run()
    path = APP.parents[1] / "data/raw/images/Cars2.png"
    app.get("file_uploader")[0].upload(path.name, path.read_bytes(), "image/png").run()
    assert app.session_state["uploaded_vehicle"][0] == path.name
    app.button(key="analyze").click().run()
    assert not app.exception
    assert any("Lecture à vérifier" in item.value for item in app.warning)
    payload = json.loads(app.session_state["analysis"]["json"])["plates"][0]
    assert payload["prediction"]
    assert payload["accepted_text"] is None


def test_invalid_upload_is_reported_and_can_be_cleared():
    app = new_app()
    app.session_state["uploaded_vehicle"] = ("illisible.png", b"invalid image")
    app.run()

    assert not app.exception
    assert "illisible" in app.error[0].value
    assert app.button(key="analyze").disabled
    app.button(key="clear_source").click().run()
    assert not app.error
    assert not app.button(key="analyze").disabled


def set_result(app: AppTest, status: str, plates: list[PlatePipelineOutput]) -> None:
    image = np.full((40, 60, 3), 255, dtype=np.uint8)
    timing = dict.fromkeys(("total_ms", "detection_ms", "extraction_ms", "segmentation_ms", "recognition_ms"), 0.0)
    result = PipelineResult(status, [60, 40], plates, image, timing)
    app.session_state["analysis"] = {
        "result": result, "annotated": image, "png": png_bytes(image), "json": result_json("test.png", result)
    }


def test_no_plate_still_allows_download():
    app = new_app()
    set_result(app, "no_plate_detected", [])
    app.run()

    assert not app.exception
    assert "Aucune plaque détectée" in app.info[0].value
    assert len(app.get("download_button")) == 3


def test_multiple_plates_show_individual_failure_states():
    app = new_app()
    small = PlatePipelineOutput(0, [0, 0, 4, 4], 0.42, np.zeros((4, 4, 3), dtype=np.uint8),
                                [4, 4], "plate_too_small", "", [], None, 0.0, 0.0, 0.0)
    empty = PlatePipelineOutput(1, [1, 1, 50, 30], 0.52, np.zeros((29, 49, 3), dtype=np.uint8),
                                [49, 29], "segmentation_empty", "", [], None, 0.0, 0.0, 0.0)
    set_result(app, "segmentation_failed", [small, empty])
    app.run()

    assert not app.exception
    assert any("Plaque trop petite" in warning.value for warning in app.warning)
    app.selectbox(key="selected_plate").select_index(1).run()
    assert any("Aucun caractère isolé" in warning.value for warning in app.warning)


def test_performance_pages_read_historical_metrics_and_show_method():
    app = new_app()
    app.session_state["page"] = "Performances"
    app.run()
    assert not app.exception
    values = [metric.value for metric in app.metric]
    assert values[:2] == ["16/29", "13/14"]
    assert values[-3:] == ["86,15 %", "77,02 %", "0,00 %"]

    method = new_app()
    method.session_state["page"] = "Méthode"
    method.run()
    assert not method.exception
    assert any("HOG" in caption.value for caption in method.caption)
