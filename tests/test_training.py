import json

import numpy as np
from PIL import Image

from training.evaluate import choose_threshold, score
from training.prepare import read_split, save_small_copies
from wildtrack.image import HEIGHT, WIDTH, shrink, to_array


def test_model_input_has_the_right_shape():
    array = to_array(shrink(Image.new("L", (1024, 747))))
    assert array.shape == (3, HEIGHT, WIDTH) and array.dtype == np.float32


def test_the_printed_strip_is_removed():
    image = Image.new("RGB", (1000, 1000), "black")
    image.paste("white", (0, 950, 1000, 1000))
    assert np.asarray(shrink(image)).max() < 40


def test_split_leaves_out_photos_with_two_animals(tmp_path):
    (tmp_path / "train_annotations.json").write_text(json.dumps({
        "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}],
        "images": [{"id": "a", "file_name": "a.jpg"}, {"id": "b", "file_name": "b.jpg"}],
        "annotations": [{"image_id": "a", "category_id": 1}, {"image_id": "a", "category_id": 1},
                        {"image_id": "b", "category_id": 1}, {"image_id": "b", "category_id": 2}],
    }))
    assert read_split(tmp_path, "train") == [("a.jpg", "cat")]


def test_unreadable_photos_are_skipped(tmp_path):
    Image.new("RGB", (50, 50)).save(tmp_path / "good.jpg")
    (tmp_path / "bad.jpg").write_bytes(b"broken")
    assert save_small_copies(tmp_path, tmp_path / "small", ["good.jpg", "bad.jpg"]) == {"good.jpg"}


def test_scores():
    probabilities = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.45, 0.55]])
    result = score(probabilities, np.array([0, 0, 1, 0]), ["cat", "dog"], threshold=0.7)
    assert result["accuracy_percent"] == 75
    assert result["balanced_accuracy_percent"] == 83.3
    assert result["answered_percent"] == 50 and result["accuracy_when_answered_percent"] == 100
    assert result["top_mistakes"] == {"cat called dog": 1}


def test_threshold_reaches_the_target():
    probabilities = np.array([[0.95, 0.05]] * 9 + [[0.6, 0.4]] * 5)
    assert 0.6 < choose_threshold(probabilities, np.array([0] * 9 + [1] * 5)) <= 0.95
