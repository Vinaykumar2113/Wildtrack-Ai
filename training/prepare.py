"""Read the CCT20 benchmark and save small copies of its photos.

CCT20 splits photos by camera location, not at random:
  train, cis_*   the same 10 locations
  trans_*        10 other locations, never seen in training
"""
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from wildtrack.image import shrink

SPLITS = ("train", "cis_val", "trans_val", "cis_test", "trans_test")


def read_split(folder: Path, split: str) -> list[tuple[str, str]]:
    """Return (file name, label) pairs. Photos with two kinds of animal are left out."""
    data = json.loads(next(folder.rglob(f"{split}_annotations.json")).read_text())
    names = {c["id"]: c["name"] for c in data["categories"]}
    files = {i["id"]: i["file_name"] for i in data["images"]}
    labels = defaultdict(set)
    for annotation in data["annotations"]:
        labels[annotation["image_id"]].add(names[annotation["category_id"]])
    return sorted((files[i], next(iter(found))) for i, found in labels.items() if len(found) == 1 and i in files)


def _save_small(paths: tuple[Path, Path]) -> bool:
    source, target = paths
    try:
        with Image.open(source) as image:
            shrink(image).save(target, "JPEG", quality=90)
        return True
    except OSError:
        return False


def save_small_copies(images: Path, target: Path, names: list[str]) -> set[str]:
    """Return the names that could be read."""
    target.mkdir(parents=True, exist_ok=True)
    jobs = [(images / n, target / n) for n in names if not (target / n).exists()]
    with ProcessPoolExecutor() as pool:
        ok = dict(zip((j[1].name for j in jobs), pool.map(_save_small, jobs, chunksize=64)))
    return {n for n in names if ok.get(n, True)}
