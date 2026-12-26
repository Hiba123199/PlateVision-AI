"""CLI entrypoint for Phase 1: exploration, preprocessing, YOLO preparation, and validation."""

from __future__ import annotations

import argparse
import json

from src.preprocessing.dataset_explorer import explore_dataset
from src.preprocessing.report_generator import generate_phase1_markdown_report
from src.preprocessing.yolo_preparation import prepare_yolo_dataset, validate_yolo_dataset
from src.utils import load_config


def main() -> None:
    """Execute the full Phase 1 pipeline cleanly from YAML config."""
    parser = argparse.ArgumentParser(description="PlateVision AI — Phase 1 Pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config relative to project root.",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    print("[1/4] Exploring raw dataset...")
    explore_stats = explore_dataset(config)
    print(f"      Valid pairs: {explore_stats['counts']['valid_readable_pairs']} / {explore_stats['counts']['total_images']}")

    print("[2/4] Preparing 320x320 letterboxed dataset, 70/15/15 splits, and YOLO labels...")
    prepare_yolo_dataset(config)

    print("[3/4] Validating YOLO dataset consistency and zero data leakage...")
    validation_summary = validate_yolo_dataset(config)
    print(f"      Validation status: {validation_summary['status']}")

    print("[4/4] Generating Phase 1 Markdown report...")
    report_path = generate_phase1_markdown_report(explore_stats, validation_summary)
    print(f"      Report written to: {report_path}")
    print(json.dumps(validation_summary["splits"], indent=2))


if __name__ == "__main__":
    main()
