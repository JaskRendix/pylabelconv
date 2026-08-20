from unittest.mock import patch

import pytest

from pylabelconv.structs import BoundingBox, COCODataset
from pylabelconv.transform import (
    convert_yolo_to_coco,
    discover_yolo_dataset,
    parse_yolo_line,
)


def test_parse_yolo_line_valid():
    result = parse_yolo_line("0 0.5 0.5 0.2 0.4", img_w=100, img_h=200)
    class_id, bbox = result
    assert class_id == 0
    assert isinstance(bbox, BoundingBox)
    assert bbox.width == pytest.approx(20)
    assert bbox.height == pytest.approx(80)


@pytest.mark.parametrize(
    "line",
    [
        "",  # empty
        "0 0.5 0.5 0.2",  # too few fields
        "not numbers",  # invalid tokens
    ],
)
def test_parse_yolo_line_invalid(line):
    assert parse_yolo_line(line, 100, 200) is None


def test_parse_yolo_line_clipped_to_bounds():
    # Box extends outside image → must be clipped
    result = parse_yolo_line("0 0.95 0.95 0.2 0.2", img_w=100, img_h=100)
    class_id, bbox = result
    assert bbox.x_min >= 0
    assert bbox.y_min >= 0
    assert bbox.width <= 100 - bbox.x_min
    assert bbox.height <= 100 - bbox.y_min


def test_parse_yolo_line_zero_area_dropped():
    # width or height becomes zero after clipping → drop
    result = parse_yolo_line("0 0.0 0.0 0.0 0.0", img_w=100, img_h=100)
    assert result is None


def test_convert_missing_split_file(tmp_path):
    dataset_dir = tmp_path
    split_file = tmp_path / "train.txt"
    with pytest.raises(FileNotFoundError):
        convert_yolo_to_coco(dataset_dir, split_file, ["cat", "dog"])


def test_convert_empty_split_file(tmp_path):
    dataset_dir = tmp_path
    split_file = tmp_path / "train.txt"
    split_file.write_text("", encoding="utf-8")

    ds = convert_yolo_to_coco(dataset_dir, split_file, ["cat"])
    assert isinstance(ds, COCODataset)
    assert ds.images == []
    assert ds.annotations == []
    assert len(ds.categories) == 1


def test_convert_skips_missing_images(tmp_path):
    dataset_dir = tmp_path
    split_file = tmp_path / "train.txt"
    split_file.write_text("missing.jpg\n", encoding="utf-8")

    ds = convert_yolo_to_coco(dataset_dir, split_file, ["cat"])
    assert ds.images == []
    assert ds.annotations == []


def test_convert_image_and_label(tmp_path):
    dataset_dir = tmp_path

    # Create image file
    img = dataset_dir / "img1.jpg"
    img.write_bytes(b"fake image")  # imagesize.get will be mocked

    # Create YOLO label file
    label = dataset_dir / "img1.txt"
    label.write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    # Split file
    split_file = dataset_dir / "train.txt"
    split_file.write_text("img1.jpg\n", encoding="utf-8")

    # Mock imagesize.get
    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 200)):
        ds = convert_yolo_to_coco(dataset_dir, split_file, ["cat"])

    assert len(ds.images) == 1
    assert len(ds.annotations) == 1

    img_obj = ds.images[0]
    ann_obj = ds.annotations[0]

    assert img_obj.file_name == "img1.jpg"
    assert ann_obj.category_id == 1  # YOLO 0 → COCO 1
    assert ann_obj.image_id == img_obj.id


def test_convert_multiple_annotations(tmp_path):
    dataset_dir = tmp_path

    img = dataset_dir / "img.jpg"
    img.write_bytes(b"fake")

    label = dataset_dir / "img.txt"
    label.write_text(
        "0 0.5 0.5 0.2 0.4\n" "1 0.5 0.5 0.1 0.1\n",
        encoding="utf-8",
    )

    split_file = dataset_dir / "train.txt"
    split_file.write_text("img.jpg\n", encoding="utf-8")

    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 200)):
        ds = convert_yolo_to_coco(dataset_dir, split_file, ["cat", "dog"])

    assert len(ds.annotations) == 2
    assert ds.annotations[0].id == 1
    assert ds.annotations[1].id == 2


def test_convert_skips_invalid_yolo_lines(tmp_path):
    dataset_dir = tmp_path

    img = dataset_dir / "img.jpg"
    img.write_bytes(b"fake")

    label = dataset_dir / "img.txt"
    label.write_text(
        "invalid line\n" "0 0.5 0.5 0.2 0.4\n",
        encoding="utf-8",
    )

    split_file = dataset_dir / "train.txt"
    split_file.write_text("img.jpg\n", encoding="utf-8")

    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 200)):
        ds = convert_yolo_to_coco(dataset_dir, split_file, ["cat"])

    assert len(ds.annotations) == 1


def test_convert_segmentation_correct(tmp_path):
    dataset_dir = tmp_path

    img = dataset_dir / "img.jpg"
    img.write_bytes(b"fake")

    label = dataset_dir / "img.txt"
    label.write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    split_file = dataset_dir / "train.txt"
    split_file.write_text("img.jpg\n", encoding="utf-8")

    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 200)):
        ds = convert_yolo_to_coco(dataset_dir, split_file, ["cat"])

    ann = ds.annotations[0]
    seg = ann.segmentation[0]

    # segmentation is a rectangle: [x_min, y_min, x_max, y_min, x_max, y_max, x_min, y_max]
    assert len(seg) == 8
    assert seg[0] == ann.bbox[0]
    assert seg[1] == ann.bbox[1]


def test_convert_absolute_paths(tmp_path):
    dataset_dir = tmp_path

    img = tmp_path / "abs.jpg"
    img.write_bytes(b"fake")

    label = tmp_path / "abs.txt"
    label.write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    split_file = tmp_path / "train.txt"
    split_file.write_text(str(img) + "\n", encoding="utf-8")

    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 200)):
        ds = convert_yolo_to_coco(dataset_dir, split_file, ["cat"])

    assert len(ds.images) == 1
    assert ds.images[0].file_name == "abs.jpg"


def test_convert_skips_out_of_bounds_class_id(tmp_path):
    dataset_dir = tmp_path
    img = dataset_dir / "img.jpg"
    img.write_bytes(b"fake")

    label = dataset_dir / "img.txt"
    # Class index 5 is out of bounds for a single-class list ["cat"]
    label.write_text("5 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    split_file = dataset_dir / "train.txt"
    split_file.write_text("img.jpg\n", encoding="utf-8")

    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 200)):
        ds = convert_yolo_to_coco(dataset_dir, split_file, ["cat"])

    assert len(ds.annotations) == 0


def test_convert_subdirectory_image_path(tmp_path):
    dataset_dir = tmp_path
    img_dir = dataset_dir / "images" / "train"
    img_dir.mkdir(parents=True)

    img = img_dir / "img1.jpg"
    img.write_bytes(b"fake image")

    label_dir = dataset_dir / "labels" / "train"
    label_dir.mkdir(parents=True)

    label = label_dir / "img1.txt"
    label.write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    split_file = dataset_dir / "train.txt"
    # Depending on how your converter handles relative subfolders (e.g. searching images/ or falling back):
    split_file.write_text("images/train/img1.jpg\n", encoding="utf-8")

    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 200)):
        ds = convert_yolo_to_coco(dataset_dir, split_file, ["cat"])

    assert len(ds.images) == 1


def test_parse_yolo_line_negative_class_id():
    # parse_yolo_line accepts it; convert_yolo_to_coco will later skip it
    class_id, bbox = parse_yolo_line("-1 0.5 0.5 0.2 0.4", 100, 200)
    assert class_id == -1
    assert isinstance(bbox, BoundingBox)


def test_parse_yolo_line_float_class_id():
    # float class ID should cause ValueError → return None
    assert parse_yolo_line("0.5 0.5 0.5 0.2 0.4", 100, 200) is None


@pytest.mark.parametrize(
    "line",
    [
        "0 nan 0.5 0.2 0.4",
        "0 0.5 inf 0.2 0.4",
    ],
)
def test_parse_yolo_line_nan_inf(line):
    assert parse_yolo_line(line, 100, 200) is None


def test_parse_yolo_line_coordinates_over_one():
    # A box completely outside the image bounds should be dropped (return None)
    result = parse_yolo_line("0 1.5 1.5 0.5 0.5", 100, 100)
    assert result is None


def test_discover_yolo_dataset_ignores_non_images(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.txt").write_text("not image")
    (tmp_path / "c.md").write_text("not image")

    found = discover_yolo_dataset(tmp_path)
    assert [p.name for p in found] == ["a.jpg"]


def test_discover_yolo_dataset_uppercase_extensions(tmp_path):
    (tmp_path / "A.JPG").write_bytes(b"x")
    found = discover_yolo_dataset(tmp_path)
    assert found[0].name == "A.JPG"


def test_convert_class_id_equal_len(tmp_path):
    img = tmp_path / "img.jpg"
    img.write_bytes(b"x")

    label = tmp_path / "img.txt"
    # class_id == len(class_names) → out of bounds → skip
    label.write_text("1 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    split = tmp_path / "train.txt"
    split.write_text("img.jpg\n")

    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 200)):
        ds = convert_yolo_to_coco(tmp_path, split, ["cat"])

    assert len(ds.annotations) == 0


def test_convert_negative_class_id(tmp_path):
    img = tmp_path / "img.jpg"
    img.write_bytes(b"x")

    label = tmp_path / "img.txt"
    label.write_text("-1 0.5 0.5 0.2 0.4\n")

    split = tmp_path / "train.txt"
    split.write_text("img.jpg\n")

    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 200)):
        ds = convert_yolo_to_coco(tmp_path, split, ["cat"])

    assert len(ds.annotations) == 0


def test_convert_empty_class_names(tmp_path):
    img = tmp_path / "img.jpg"
    img.write_bytes(b"x")

    label = tmp_path / "img.txt"
    label.write_text("0 0.5 0.5 0.2 0.4\n")

    split = tmp_path / "train.txt"
    split.write_text("img.jpg\n")

    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 200)):
        ds = convert_yolo_to_coco(tmp_path, split, [])

    # No categories → no annotations allowed
    assert ds.categories == []
    assert ds.annotations == []


def test_convert_zero_image_size(tmp_path):
    img = tmp_path / "img.jpg"
    img.write_bytes(b"x")

    label = tmp_path / "img.txt"
    label.write_text("0 0.5 0.5 0.2 0.4\n")

    split = tmp_path / "train.txt"
    split.write_text("img.jpg\n")

    # With zero image size, COCOImage validation fails, so the image is skipped entirely
    with patch("pylabelconv.transform.imagesize.get", return_value=(0, 0)):
        ds = convert_yolo_to_coco(tmp_path, split, ["cat"])

    assert len(ds.images) == 0
    assert len(ds.annotations) == 0


def test_convert_imagesize_exception(tmp_path):
    img = tmp_path / "img.jpg"
    img.write_bytes(b"x")

    split = tmp_path / "train.txt"
    split.write_text("img.jpg\n")

    with patch("pylabelconv.transform.imagesize.get", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError):
            convert_yolo_to_coco(tmp_path, split, ["cat"])


def test_convert_empty_label_file(tmp_path):
    img = tmp_path / "img.jpg"
    img.write_bytes(b"x")

    label = tmp_path / "img.txt"
    label.write_text("", encoding="utf-8")

    split = tmp_path / "train.txt"
    split.write_text("img.jpg\n")

    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 200)):
        ds = convert_yolo_to_coco(tmp_path, split, ["cat"])

    assert len(ds.annotations) == 0


def test_convert_whitespace_label_lines(tmp_path):
    img = tmp_path / "img.jpg"
    img.write_bytes(b"x")

    label = tmp_path / "img.txt"
    label.write_text("   \n\t\n", encoding="utf-8")

    split = tmp_path / "train.txt"
    split.write_text("img.jpg\n")

    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 200)):
        ds = convert_yolo_to_coco(tmp_path, split, ["cat"])

    assert len(ds.annotations) == 0


def test_convert_annotation_id_sequence(tmp_path):
    img1 = tmp_path / "a.jpg"
    img2 = tmp_path / "b.jpg"
    img1.write_bytes(b"x")
    img2.write_bytes(b"x")

    (tmp_path / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    (tmp_path / "b.txt").write_text("0 0.5 0.5 0.2 0.4\n")

    split = tmp_path / "train.txt"
    split.write_text("a.jpg\nb.jpg\n")

    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 200)):
        ds = convert_yolo_to_coco(tmp_path, split, ["cat"])

    assert ds.annotations[0].id == 1
    assert ds.annotations[1].id == 2


def test_convert_clipped_segmentation(tmp_path):
    img = tmp_path / "img.jpg"
    img.write_bytes(b"x")

    label = tmp_path / "img.txt"
    # Box extends outside image → clipping happens
    label.write_text("0 1.2 1.2 0.5 0.5\n")

    split = tmp_path / "train.txt"
    split.write_text("img.jpg\n")

    with patch("pylabelconv.transform.imagesize.get", return_value=(100, 100)):
        ds = convert_yolo_to_coco(tmp_path, split, ["cat"])

    ann = ds.annotations[0]
    x_min, y_min, w, h = ann.bbox
    x_max = x_min + w
    y_max = y_min + h

    assert ann.segmentation[0] == [
        x_min,
        y_min,
        x_max,
        y_min,
        x_max,
        y_max,
        x_min,
        y_max,
    ]
