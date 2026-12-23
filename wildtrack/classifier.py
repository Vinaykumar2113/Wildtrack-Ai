import json
from pathlib import Path

import numpy as np
import onnxruntime
from PIL import Image

from .image import shrink, to_array

MODEL = Path(__file__).resolve().parent.parent / "model"


class Classifier:
    def __init__(self, folder: Path = MODEL):
        info = json.loads((folder / "labels.json").read_text())
        self.classes, self.threshold = info["classes"], info["threshold"]
        self.session = onnxruntime.InferenceSession(folder / "wildtrack.onnx", providers=["CPUExecutionProvider"])

    def predict(self, image: Image.Image) -> tuple[str, float]:
        """Return the most likely class and how sure the model is, from 0 to 1."""
        batch = to_array(shrink(image))[None]
        probabilities = self.session.run(None, {"photos": batch})[0][0]
        best = int(np.argmax(probabilities))
        return self.classes[best], float(probabilities[best])
