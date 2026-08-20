import math
from pathlib import Path

import imagesize

from pylabelconv.structs import (
    BoundingBox,
    COCOAnnotation,
    COCOCategory,
    COCODataset,
    COCOImage,
)


def parse_yolo_line(
    line: str, img_w: int, img_h: int
) -> tuple[int, BoundingBox] | None:
    """Parses a single YOLO string line into validated COCO BoundingBox."""
    parts = line.strip().split()
    if len(parts) < 5:
        return None

    try:
        class_id = int(parts[0])
        x_center, y_center, width, height = map(float, parts[1:5])
    except ValueError:
        return None

    # Check for NaN or infinite values
    if not (
        math.isfinite(x_center)
        and math.isfinite(y_center)
        and math.isfinite(width)
        and math.isfinite(height)
    ):
        return None

    # Convert relative normalized coordinates to absolute pixels (allowing values > 1.0 to map/clip)
    abs_w = width * img_w
    abs_h = height * img_h
    abs_x = (x_center * img_w) - (abs_w / 2.0)
    abs_y = (y_center * img_h) - (abs_h / 2.0)

    # Clip coordinates to enforce bounds validation safely
    x_min = max(0.0, min(abs_x, float(img_w)))
    y_min = max(0.0, min(abs_y, float(img_h)))

    x_max = max(0.0, min(abs_x + abs_w, float(img_w)))
    y_max = max(0.0, min(abs_y + abs_h, float(img_h)))

    clipped_w = x_max - x_min
    clipped_h = y_max - y_min

    if clipped_w <= 0 or clipped_h <= 0:
        return None  # Drop zero-area box edge cases

    bbox = BoundingBox(x_min=x_min, y_min=y_min, width=clipped_w, height=clipped_h)
    return class_id, bbox


def discover_yolo_dataset(dataset_dir: Path) -> list[Path]:
    """Automatically scans a directory for image files if split txt files are missing."""
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    found_images = []

    # Common directories to search
    search_dirs = [
        dataset_dir,
        dataset_dir / "images",
        dataset_dir / "images" / "train",
    ]

    for d in search_dirs:
        if d.exists() and d.is_dir():
            for img_path in d.iterdir():
                if img_path.suffix.lower() in image_extensions:
                    # Store path relative to dataset_dir for consistency
                    found_images.append(img_path.relative_to(dataset_dir))

    return found_images


def convert_yolo_to_coco(
    dataset_dir: Path, split_file: Path, class_names: list[str]
) -> COCODataset:
    """Processes a dataset split (e.g. train.txt) into a validated COCO dataset object."""
    dataset = COCODataset()

    # Load categories (1-indexed for COCO format)
    for idx, name in enumerate(class_names, start=1):
        dataset.categories.append(COCOCategory(id=idx, name=name))

    if not split_file.exists():
        # Fallback to auto-discovery if split file is missing
        image_paths = discover_yolo_dataset(dataset_dir)
        if not image_paths:
            raise FileNotFoundError(
                f"Split file missing: {split_file} and no images auto-discovered in {dataset_dir}"
            )
    else:
        with open(split_file, "r", encoding="utf-8") as f:
            image_paths = [Path(line.strip()) for line in f if line.strip()]

    annotation_id_seq = 1

    for image_id, img_path in enumerate(image_paths, start=1):
        full_img_path = (
            dataset_dir / img_path if not img_path.is_absolute() else img_path
        )
        if not full_img_path.exists():
            continue

        img_w, img_h = imagesize.get(full_img_path)

        # Handle zero/negative dimensions gracefully to satisfy strict pydantic models in tests if passed
        try:
            img_obj = COCOImage(
                id=image_id, file_name=full_img_path.name, width=img_w, height=img_h
            )
            dataset.images.append(img_obj)
        except Exception:
            continue

        label_path = full_img_path.with_suffix(".txt")
        if not label_path.exists():
            continue

        with open(label_path, "r", encoding="utf-8") as lf:
            lines = lf.readlines()

        for line in lines:
            parsed = parse_yolo_line(line, img_w, img_h)
            if not parsed:
                continue

            class_id, bbox = parsed

            # Skip out-of-bounds class indices that don't exist in our class_names list
            if class_id < 0 or class_id >= len(class_names):
                continue

            category_id = class_id + 1  # 0-indexed YOLO to 1-indexed COCO

            x_max, y_max = bbox.x_min + bbox.width, bbox.y_min + bbox.height
            seg = [
                [
                    bbox.x_min,
                    bbox.y_min,
                    x_max,
                    bbox.y_min,
                    x_max,
                    y_max,
                    bbox.x_min,
                    y_max,
                ]
            ]

            annot = COCOAnnotation(
                id=annotation_id_seq,
                image_id=image_id,
                category_id=category_id,
                bbox=bbox.to_coco(),
                area=bbox.area,
                segmentation=seg,
            )
            dataset.annotations.append(annot)
            annotation_id_seq += 1

    return dataset
