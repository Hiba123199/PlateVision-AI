"""Phase 8 Streamlit workflows and exported results."""

import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from streamlit.testing.v1 import AppTest

from app.presentation import png_bytes, result_json, result_zip
from dataclasses import replace
from app.analysis import AppResult, AppPlate


APP = Path(__file__).resolve().parents[1] / "app/app.py"


def new_app() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=60)


def test_demo_uses_paddleocr_only_and_exports_analysis():
    app = new_app().run()
    assert not app.selectbox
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
    assert not app.dataframe
    assert payload["plates"][0]["ocr_engines"].keys() == {"paddleocr"}
    assert "knn" not in analysis["json"].decode().lower()
    assert "easyocr" not in analysis["json"].decode().lower()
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


def test_previous_comparison_is_discarded():
    app = new_app()
    app.session_state["analysis"] = {"result": AppResult("success", [], [], None, {}, mode="comparison")}
    app.run()
    assert not app.exception
    assert "analysis" not in app.session_state
    assert not app.get("download_button")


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


def set_result(app: AppTest, status: str, plates: list[AppPlate]) -> None:
    image = np.full((40, 60, 3), 255, dtype=np.uint8)
    timing = dict.fromkeys(("total_ms", "detection_ms", "extraction_ms", "preprocess_ms", "recognition_ms"), 0.0)
    result = AppResult(status, [60, 40], plates, image, timing)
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


def test_multiple_plates_show_individual_scores():
    app = new_app()
    app.run()
    app.button(key="analyze").click().run()
    first = app.session_state["analysis"]["result"].plates[0]
    second = replace(first, plate_index=1, detection_confidence=0.52)
    set_result(app, "success", [first, second])
    app.run()
    assert not app.exception
    assert any("P01" in item.value for item in app.caption)
    app.selectbox(key="selected_plate").select_index(1).run()
    assert not app.exception
    assert any("P02" in item.value and "52,0 %" in item.value for item in app.caption)


def test_performance_pages_read_paddleocr_metrics_and_show_method():
    app = new_app()
    app.session_state["page"] = "Performances"
    app.run()
    assert not app.exception
    values = [metric.value for metric in app.metric]
    assert values[:2] == ["16/29", "13/14"]
    assert values[-3:] == ["86,15 %", "35/67", "24/28"]

    method = new_app()
    method.session_state["page"] = "Méthode"
    method.run()
    assert not method.exception
    assert [item.value for item in method.caption][-4:] == ["YOLOv8-nano", "OpenCV", "PaddleOCR", "Vérification"]
