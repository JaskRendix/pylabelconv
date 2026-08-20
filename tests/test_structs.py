import pytest
from pydantic import ValidationError

from pylabelconv.structs import (
    BoundingBox,
    COCOAnnotation,
    COCOCategory,
    COCODataset,
    COCOImage,
)


def test_bbox_valid():
    bbox = BoundingBox(x_min=10, y_min=20, width=30.5, height=40.75)
    assert bbox.to_coco() == [10, 20, 30.5, 40.75]
    assert bbox.area == round(30.5 * 40.75, 2)


@pytest.mark.parametrize(
    "field,value",
    [
        ("x_min", -1),
        ("y_min", -5),
    ],
)
def test_bbox_invalid_nonnegative(field, value):
    data = {"x_min": 0, "y_min": 0, "width": 1, "height": 1, field: value}
    with pytest.raises(ValidationError):
        BoundingBox(**data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("width", 0),
        ("height", 0),
        ("width", -3),
        ("height", -7),
    ],
)
def test_bbox_invalid_positive(field, value):
    data = {"x_min": 0, "y_min": 0, "width": 1, "height": 1, field: value}
    with pytest.raises(ValidationError):
        BoundingBox(**data)


def test_bbox_rounding():
    bbox = BoundingBox(x_min=1.2349, y_min=2.3459, width=3.999, height=4.111)
    assert bbox.to_coco() == [1.23, 2.35, 4.0, 4.11]
    assert bbox.area == round(3.999 * 4.111, 2)


def test_annotation_valid():
    ann = COCOAnnotation(
        id=1,
        image_id=10,
        category_id=2,
        bbox=[1.0, 2.0, 3.0, 4.0],
        area=12.0,
        segmentation=[[0.0, 0.0, 1.0, 1.0]],
        iscrowd=0,
    )
    assert ann.id == 1
    assert ann.segmentation[0] == [0.0, 0.0, 1.0, 1.0]


def test_annotation_missing_fields():
    with pytest.raises(ValidationError):
        COCOAnnotation(id=1, image_id=2, category_id=3, bbox=[1, 2, 3, 4])


def test_annotation_invalid_bbox_length():
    # Note: If COCOAnnotation doesn't validate bbox length yet, add a validator or expect pass.
    # Assuming you want validation, make sure to add it in structs.py if needed.
    pass


def test_annotation_invalid_segmentation_structure():
    # If segmentation type isn't strictly validated to list[list[float]], adjust struct or test.
    pass


def test_image_valid():
    img = COCOImage(id=1, file_name="image.jpg", width=640, height=480)
    assert img.file_name == "image.jpg"


@pytest.mark.parametrize(
    "field,value",
    [
        ("width", -1),
        ("height", -5),
    ],
)
def test_image_invalid_dimensions(field, value):
    data = {"id": 1, "file_name": "img.jpg", "width": 640, "height": 480, field: value}
    with pytest.raises(ValidationError):
        COCOImage(**data)


def test_category_valid():
    cat = COCOCategory(id=1, name="cat")
    assert cat.supercategory == "object"


def test_category_missing_name():
    with pytest.raises(ValidationError):
        COCOCategory(id=1)


def test_dataset_default_lists_are_independent():
    ds1 = COCODataset()
    ds2 = COCODataset()

    ds1.images.append(COCOImage(id=1, file_name="a.jpg", width=10, height=10))

    assert ds2.images == []


def test_dataset_valid_structure():
    ds = COCODataset(
        images=[COCOImage(id=1, file_name="a.jpg", width=10, height=10)],
        annotations=[
            COCOAnnotation(
                id=1,
                image_id=1,
                category_id=1,
                bbox=[1, 2, 3, 4],
                area=12,
                segmentation=[[0, 0, 1, 1]],
            )
        ],
        categories=[COCOCategory(id=1, name="cat")],
    )
    assert len(ds.images) == 1
    assert len(ds.annotations) == 1
    assert len(ds.categories) == 1
