"""Turn a photo into the model's input. Training and the app both use this file."""
import numpy as np
from PIL import Image, ImageOps

WIDTH, HEIGHT = 320, 240
# The average color and spread of ImageNet, which the starting weights were trained with.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def shrink(image: Image.Image) -> Image.Image:
    """Resize the whole frame, without the strips where cameras print the date and place.

    Left in, that text could let the model recognize the camera instead of the animal.
    """
    image.draft("RGB", (WIDTH * 2, HEIGHT * 2))  # a faster way to open large JPEGs
    image = ImageOps.exif_transpose(image).convert("RGB")
    strip = round(image.height * 0.06)
    return image.crop((0, strip, image.width, image.height - strip)).resize((WIDTH, HEIGHT), Image.BILINEAR)


def to_array(image: Image.Image) -> np.ndarray:
    pixels = (np.asarray(image, dtype=np.float32) / 255 - MEAN) / STD
    return pixels.transpose(2, 0, 1)
