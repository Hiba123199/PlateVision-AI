from src.evaluation.final_ocr_evaluation import engine_metrics, match_plates


def test_detection_match_is_unique():
    refs = [{"bbox_xyxy": [0,0,10,10]},{"bbox_xyxy": [20,20,30,30]}]
    boxes = [[0,0,10,10],[0,0,10,10],[20,20,30,30]]
    assert match_plates(boxes, refs, .5) == {0:(0,1.),1:(2,1.)}


def test_ocr_coverage_counts_missed_plates_and_separates_unscored_accepts():
    def row(text, reference, matched, accepted, readability="readable"):
        return {"truth":reference,"matched":matched,"readability":readability,
                "readings":{"paddleocr":{"prediction":text,"accepted":accepted,"review_reasons":[]}}}

    images = [{"detections":3,"engine_ms":{"paddleocr":4.},"end_to_end_ms":{"paddleocr":6.}}]
    rows = [row("ABC","ABC",True,"ABC"),row("ABD","ABC",True,None),row("","ABC",False,None),
            row("XYZ","",True,"XYZ","unreadable")]
    metrics = engine_metrics(rows, [], images, "paddleocr")
    assert metrics["exact_rate"] == 1/3
    assert metrics["exact_rate_matched"] == .5
    assert metrics["CER"]["D"] == 3
    assert metrics["acceptance"]["coverage_all_readable"] == 1/3
    assert metrics["acceptance"]["accuracy"] == 1.
    assert metrics["acceptance"]["rejected_detected"] == 1
    assert metrics["acceptance"]["accepted_matched_unscored"] == 1
    assert metrics["acceptance"]["all_detection_outputs_rejected"] == 1
