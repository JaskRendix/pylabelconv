import argparse
import json
import logging
import sys
from pathlib import Path

from pylabelconv.transform import convert_yolo_to_coco
from pylabelconv.visualizer import visualize_coco_predictions

logger = logging.getLogger("pylabelconv")


def setup_logging() -> None:
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        formatter = logging.Formatter("[%(levelname)s] %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Production YOLO to COCO converter pipeline CLI."
    )
    parser.add_argument(
        "data_root", type=str, help="Path to YOLO dataset root directory."
    )
    parser.add_argument(
        "output_dir", type=str, help="Path to save output COCO JSON annotations."
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Render bounding boxes onto sample images for visual verification.",
    )
    return parser


def main(argv=None) -> None:
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    root_path = Path(args.data_root)
    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    names_file = root_path / "data.names"
    if not names_file.exists():
        logger.error(f"Error: Class names file missing at {names_file}")
        sys.exit(1)

    with open(names_file, "r", encoding="utf-8") as f:
        classes = [line.strip() for line in f if line.strip()]

    splits_processed = 0

    # Dynamically find which standard splits actually exist
    for split in ["train", "val", "test"]:
        split_txt = root_path / f"{split}.txt"
        if split_txt.exists():
            logger.info(f"Processing split '{split}' using {split_txt.name}...")
            try:
                coco_data = convert_yolo_to_coco(root_path, split_txt, classes)
                out_file = out_path / f"instances_{split}.json"

                # Let serialization errors or unexpected errors bubble up during tests,
                # or catch known processing exceptions cleanly.
                dumped_data = coco_data.model_dump()

                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(json.dumps(dumped_data, indent=2), encoding="utf-8")

                logger.info(f"Successfully saved COCO annotations to {out_file}")
                splits_processed += 1

                if args.visualize:
                    vis_dir = out_path / "debug_vis"
                    logger.info(f"Generating visual debugging images in {vis_dir}...")
                    visualize_coco_predictions(root_path, coco_data, vis_dir)

            except Exception as e:
                logger.error(f"Error: {e}")
                sys.exit(1)

    # Fallback to auto-discovery if no standard split txt files were found
    if splits_processed == 0:
        logger.info(
            "No standard split files (train, val, test) found. Triggering auto-discovery..."
        )
        dummy_split = root_path / "non_existent_split.txt"
        try:
            coco_data = convert_yolo_to_coco(root_path, dummy_split, classes)
            out_file = out_path / "instances_auto.json"

            dumped_data = coco_data.model_dump()
            out_file.write_text(json.dumps(dumped_data, indent=2), encoding="utf-8")

            logger.info(f"Saved auto-discovered dataset: {out_file}")

            if args.visualize:
                vis_dir = out_path / "debug_vis"
                visualize_coco_predictions(root_path, coco_data, vis_dir)

        except Exception as e:
            if isinstance(e, TypeError):
                raise
            logger.error(f"Error: {e}")
            sys.exit(1)


if __name__ == "__main__":
    main()
