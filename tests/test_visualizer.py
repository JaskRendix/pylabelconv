from unittest.mock import MagicMock, patch

from pylabelconv.structs import COCOAnnotation, COCOCategory, COCODataset, COCOImage
from pylabelconv.visualizer import visualize_coco_predictions


def make_dataset(images, annotations, categories):
    ds = COCODataset()
    ds.images = images
    ds.annotations = annotations
    ds.categories = categories
    return ds


def test_visualizer_creates_output_dir(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "vis"
    data_dir.mkdir()

    # Minimal dataset
    img = COCOImage(id=1, file_name="img.jpg", width=100, height=100)
    cat = COCOCategory(id=1, name="cat")
    ann = COCOAnnotation(
        id=1,
        image_id=1,
        category_id=1,
        bbox=[10, 10, 20, 20],
        area=400,
        segmentation=[[10, 10, 30, 10, 30, 30, 10, 30]],
    )

    (data_dir / "img.jpg").write_bytes(b"fake")

    ds = make_dataset([img], [ann], [cat])

    with patch("pylabelconv.visualizer.Image.open") as mock_open:
        mock_img = MagicMock()
        mock_open.return_value.__enter__.return_value = mock_img

        visualize_coco_predictions(data_dir, ds, out_dir)

    assert out_dir.exists()


def test_visualizer_draws_boxes_and_labels(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "vis"
    data_dir.mkdir()

    img = COCOImage(id=1, file_name="img.jpg", width=100, height=100)
    cat = COCOCategory(id=1, name="cat")
    ann = COCOAnnotation(
        id=1,
        image_id=1,
        category_id=1,
        bbox=[5, 5, 10, 10],
        area=100,
        segmentation=[[5, 5, 15, 5, 15, 15, 5, 15]],
    )

    (data_dir / "img.jpg").write_bytes(b"fake")

    ds = make_dataset([img], [ann], [cat])

    with (
        patch("pylabelconv.visualizer.Image.open") as mock_open,
        patch("pylabelconv.visualizer.ImageDraw.Draw") as mock_draw_cls,
    ):

        mock_img = MagicMock()
        mock_open.return_value.__enter__.return_value = mock_img

        mock_draw = MagicMock()
        mock_draw_cls.return_value = mock_draw

        visualize_coco_predictions(data_dir, ds, out_dir)

        # Rectangle drawn
        mock_draw.rectangle.assert_called_once()

        # Label drawn
        mock_draw.text.assert_called_once()

        # Image saved
        mock_img.save.assert_called_once()


def test_visualizer_skips_missing_images(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "vis"
    data_dir.mkdir()

    img = COCOImage(id=1, file_name="missing.jpg", width=100, height=100)
    ds = make_dataset([img], [], [])

    visualize_coco_predictions(data_dir, ds, out_dir)

    # No output created
    assert list(out_dir.iterdir()) == []


def test_visualizer_skips_images_without_annotations(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "vis"
    data_dir.mkdir()

    img = COCOImage(id=1, file_name="img.jpg", width=100, height=100)
    (data_dir / "img.jpg").write_bytes(b"fake")

    ds = make_dataset([img], [], [])

    with patch("pylabelconv.visualizer.Image.open") as mock_open:
        mock_img = MagicMock()
        mock_open.return_value.__enter__.return_value = mock_img

        visualize_coco_predictions(data_dir, ds, out_dir)

        # Should still save the image (empty visualization)
        mock_img.save.assert_called_once()


def test_visualizer_respects_max_images(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "vis"
    data_dir.mkdir()

    # Create 3 images
    imgs = []
    anns = []
    cats = [COCOCategory(id=1, name="cat")]

    for i in range(1, 4):
        fname = f"img{i}.jpg"
        (data_dir / fname).write_bytes(b"fake")
        imgs.append(COCOImage(id=i, file_name=fname, width=100, height=100))
        anns.append(
            COCOAnnotation(
                id=i,
                image_id=i,
                category_id=1,
                bbox=[10, 10, 20, 20],
                area=400,
                segmentation=[[10, 10, 30, 10, 30, 30, 10, 30]],
            )
        )

    ds = make_dataset(imgs, anns, cats)

    with patch("pylabelconv.visualizer.Image.open") as mock_open:
        mock_img = MagicMock()
        mock_open.return_value.__enter__.return_value = mock_img

        visualize_coco_predictions(data_dir, ds, out_dir, max_images=2)

        # Only 2 images saved
        assert mock_img.save.call_count == 2
