"""Checks that the saved model loads and gives sensible output. Its accuracy is in model/results.md."""
from pathlib import Path

import pytest
from PIL import Image

from wildtrack.classifier import Classifier

EXAMPLES = sorted((Path(__file__).parent.parent / "examples").glob("*.jpg"))


@pytest.fixture(scope="module")
def classifier():
    return Classifier()


def test_examples_exist():
    assert len(EXAMPLES) == 6


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_model_answers_for_every_example(classifier, path):
    with Image.open(path) as image:
        species, confidence = classifier.predict(image)
    assert species in classifier.classes and 0 < confidence <= 1


def test_answers_differ_between_photos(classifier):
    answers = set()
    for path in EXAMPLES:
        with Image.open(path) as image:
            answers.add(classifier.predict(image)[0])
    assert len(answers) > 2
