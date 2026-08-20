from unittest.mock import MagicMock, patch

import pytest

from pylabelconv.cli import main


def write_names_file(path, classes=("cat", "dog")):
    names_path = path / "data.names"
    names_path.write_text("\n".join(classes), encoding="utf-8")
    return names_path


def test_run_split_missing_txt_exits_if_no_images(tmp_path):
    write_names_file(tmp_path)
    with pytest.raises(SystemExit) as exc_info:
        main([str(tmp_path), str(tmp_path / "out")])
    assert exc_info.value.code == 1


def test_run_auto_discovery_success(tmp_path):
    write_names_file(tmp_path)

    img_file = tmp_path / "image1.jpg"
    img_file.write_bytes(b"fake image data")

    out_dir = tmp_path / "out"
    mock_model = MagicMock()
    mock_model.model_dump.return_value = {"images": [], "annotations": []}

    with patch(
        "pylabelconv.cli.convert_yolo_to_coco", return_value=mock_model
    ) as mock_conv:
        main([str(tmp_path), str(out_dir)])

    assert mock_conv.call_count == 1
    assert (out_dir / "instances_auto.json").exists()


def test_run_missing_names_file(tmp_path):
    with pytest.raises(SystemExit) as exc_info:
        main([str(tmp_path), str(tmp_path / "out")])
    assert exc_info.value.code == 1


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_run_split_processed(tmp_path, split):
    write_names_file(tmp_path)
    split_file = tmp_path / f"{split}.txt"
    split_file.write_text("image1.jpg\nimage2.jpg\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    mock_model = MagicMock()
    mock_model.model_dump.return_value = {"images": [], "annotations": []}

    with patch(
        "pylabelconv.cli.convert_yolo_to_coco", return_value=mock_model
    ) as mock_conv:
        main([str(tmp_path), str(out_dir)])

    mock_conv.assert_called_once_with(tmp_path, split_file, ["cat", "dog"])
    assert (out_dir / f"instances_{split}.json").exists()


def test_run_multiple_splits(tmp_path):
    write_names_file(tmp_path)
    for split in ["train", "val", "test"]:
        (tmp_path / f"{split}.txt").write_text("img.jpg\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    mock_model = MagicMock()
    mock_model.model_dump.return_value = {"ok": True}

    with patch(
        "pylabelconv.cli.convert_yolo_to_coco", return_value=mock_model
    ) as mock_conv:
        main([str(tmp_path), str(out_dir)])

    assert mock_conv.call_count == 3
    assert (out_dir / "instances_train.json").exists()
    assert (out_dir / "instances_val.json").exists()
    assert (out_dir / "instances_test.json").exists()


def test_run_creates_output_dir(tmp_path):
    write_names_file(tmp_path)
    (tmp_path / "train.txt").write_text("img.jpg\n", encoding="utf-8")

    out_dir = tmp_path / "new_out"
    mock_model = MagicMock()
    mock_model.model_dump.return_value = {"ok": True}

    with patch("pylabelconv.cli.convert_yolo_to_coco", return_value=mock_model):
        main([str(tmp_path), str(out_dir)])

    assert out_dir.exists()


def test_empty_names_file(tmp_path):
    (tmp_path / "data.names").write_text("", encoding="utf-8")
    (tmp_path / "train.txt").write_text("img.jpg\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    mock_model = MagicMock()
    mock_model.model_dump.return_value = {"ok": True}

    with patch("pylabelconv.cli.convert_yolo_to_coco", return_value=mock_model):
        main([str(tmp_path), str(out_dir)])
    assert out_dir.exists()


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_empty_split_file(tmp_path, split):
    write_names_file(tmp_path)

    split_file = tmp_path / f"{split}.txt"
    split_file.write_text("", encoding="utf-8")

    out_dir = tmp_path / "out"
    mock_model = MagicMock()
    mock_model.model_dump.return_value = {"images": [], "annotations": []}

    with patch(
        "pylabelconv.cli.convert_yolo_to_coco", return_value=mock_model
    ) as mock_conv:
        main([str(tmp_path), str(out_dir)])

    mock_conv.assert_called_once_with(tmp_path, split_file, ["cat", "dog"])
    assert (out_dir / f"instances_{split}.json").exists()


def test_converter_exception(tmp_path):
    write_names_file(tmp_path)
    (tmp_path / "train.txt").write_text("img.jpg\n", encoding="utf-8")

    out_dir = tmp_path / "out"

    with patch(
        "pylabelconv.cli.convert_yolo_to_coco", side_effect=RuntimeError("boom")
    ):
        with pytest.raises(SystemExit) as exc_info:
            main([str(tmp_path), str(out_dir)])
        assert exc_info.value.code == 1

    assert not (out_dir / "instances_train.json").exists()


def test_wrong_argument_count():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_json_serialization_failure(tmp_path):
    write_names_file(tmp_path)
    (tmp_path / "train.txt").write_text("img.jpg\n", encoding="utf-8")

    out_dir = tmp_path / "out"

    mock_model = MagicMock()
    mock_model.model_dump.return_value = {"bad": {1, 2}}

    with patch("pylabelconv.cli.convert_yolo_to_coco", return_value=mock_model):
        with pytest.raises(SystemExit) as exc_info:
            main([str(tmp_path), str(out_dir)])
        assert exc_info.value.code == 1

    assert not (out_dir / "instances_train.json").exists()
