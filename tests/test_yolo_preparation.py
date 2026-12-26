"""Unit tests for leakage-free splitting and VOC XML parsing."""

from __future__ import annotations

from pathlib import Path

from src.preprocessing.dataset_explorer import parse_voc_xml
from src.preprocessing.yolo_preparation import _build_leakage_free_groups, split_groups


def test_leakage_free_groups_keep_duplicates_together():
    records = [
        {"stem": "img1", "md5": "aaa", "dhash": "111"},
        {"stem": "img2", "md5": "aaa", "dhash": "111"},
        {"stem": "img3", "md5": "bbb", "dhash": "222"},
        {"stem": "img4", "md5": "ccc", "dhash": "222"},  # same dhash as img3
        {"stem": "img5", "md5": "ddd", "dhash": "333"},
        {"stem": "img6", "md5": "eee", "dhash": "444"},
    ]
    groups = _build_leakage_free_groups(records)
    assert len(groups) == 4

    splits = split_groups(groups, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42)
    split_stems = {name: {item["stem"] for item in items} for name, items in splits.items()}

    # img1 & img2 must stay in the same split
    for s in split_stems.values():
        assert ("img1" in s) == ("img2" in s)
        assert ("img3" in s) == ("img4" in s)


def test_parse_voc_xml_extracts_boxes(tmp_path: Path):
    xml_file = tmp_path / "sample.xml"
    xml_file.write_text(
        """<annotation>
  <folder>images</folder>
  <filename>sample.png</filename>
  <size><width>400</width><height>300</height><depth>3</depth></size>
  <object>
    <name>licence</name>
    <bndbox><xmin>100</xmin><ymin>120</ymin><xmax>220</xmax><ymax>160</ymax></bndbox>
  </object>
</annotation>""",
        encoding="utf-8",
    )
    parsed = parse_voc_xml(xml_file)
    assert parsed["xml_width"] == 400
    assert parsed["xml_height"] == 300
    assert len(parsed["objects"]) == 1
    assert parsed["objects"][0]["name"] == "licence"
    assert parsed["objects"][0]["xmin"] == 100.0
    assert parsed["objects"][0]["ymax"] == 160.0
