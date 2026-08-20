from pathlib import Path

from PIL import Image, ImageDraw

from pylabelconv.structs import COCODataset


def visualize_coco_predictions(
    data_dir: Path, coco_model: COCODataset, output_dir: Path, max_images: int = 10
) -> None:
    """Renders COCO bounding boxes onto source images for visual verification."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Map category ID to name
    cat_map = {cat.id: cat.name for cat in coco_model.categories}

    # Map image ID to image info
    img_map = {img.id: img for img in coco_model.images}

    # Group annotations by image_id
    ann_map = {}
    for ann in coco_model.annotations:
        ann_map.setdefault(ann.image_id, []).append(ann)

    # Take up to max_images for quick visualization
    processed_count = 0
    for img_id, img_info in img_map.items():
        if processed_count >= max_images:
            break

        img_path = data_dir / img_info.file_name
        if not img_path.exists():
            continue

        try:
            with Image.open(img_path) as im:
                draw = ImageDraw.Draw(im)
                annotations = ann_map.get(img_id, [])

                for ann in annotations:
                    # COCO bbox format: [x, y, width, height]
                    x, y, w, h = ann.bbox
                    x1, y1, x2, y2 = x, y, x + w, y + h
                    label = cat_map.get(ann.category_id, "object")

                    # Draw bounding box
                    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
                    draw.text((x1 + 4, y1 + 4), label, fill="yellow")

                out_file = output_dir / f"vis_{Path(img_info.file_name).name}"
                im.save(out_file)
                processed_count += 1
        except Exception:
            continue
