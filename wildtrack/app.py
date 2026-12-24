"""WildTrack web app. Run with: uvicorn wildtrack.app:app"""
import csv
import io
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from . import store
from .classifier import Classifier

MAX_BYTES = 15 * 1024 * 1024
DATE_TAKEN = 0x9003
# The model never saw these in training, so only a person can choose them.
PERSON_ONLY = ["empty", "other animal"]

app = FastAPI(title="WildTrack AI", version="1.0.0")


@lru_cache
def get_classifier() -> Classifier:
    return Classifier()


class Decision(BaseModel):
    species: str


def date_taken(image: Image.Image) -> str | None:
    """Read the date the camera saved inside the photo."""
    text = image.getexif().get_ifd(0x8769).get(DATE_TAKEN)
    try:
        return datetime.strptime(str(text).strip("\x00 "), "%Y:%m:%d %H:%M:%S").isoformat(" ")
    except ValueError:
        return None


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/classes")
def classes(classifier: Classifier = Depends(get_classifier)):
    """What a person can choose from."""
    return classifier.classes + [c for c in PERSON_ONLY if c not in classifier.classes]


@app.post("/api/sightings", status_code=201)
def add_photo(
    file: UploadFile, camera: str = Form(min_length=1, max_length=80),
    classifier: Classifier = Depends(get_classifier),
):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Photos can be at most 15 MB")
    try:
        image = Image.open(io.BytesIO(data), formats=["JPEG", "PNG"])
        taken_at = date_taken(image)
        predicted, confidence = classifier.predict(image)
        small = ImageOps.exif_transpose(image).convert("RGB")
        small.thumbnail((480, 480))
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422, "Upload a JPG or PNG photo")
    output = io.BytesIO()
    small.save(output, "JPEG", quality=80)
    sure = confidence >= classifier.threshold
    sighting_id = store.add(
        filename=(file.filename or "photo")[:255], camera=camera.strip() or "Unknown", taken_at=taken_at,
        predicted=predicted, confidence=round(confidence, 3), species=predicted if sure else None,
        thumbnail=output.getvalue(),
    )
    return store.get(sighting_id)


@app.get("/api/sightings")
def list_sightings():
    return store.all_sightings()


@app.get("/api/sightings/{sighting_id}/photo")
def photo(sighting_id: int):
    data = store.thumbnail(sighting_id)
    if data is None:
        raise HTTPException(404, "Sighting not found")
    return Response(data, media_type="image/jpeg")


@app.put("/api/sightings/{sighting_id}")
def decide(sighting_id: int, body: Decision, classifier: Classifier = Depends(get_classifier)):
    if body.species not in classes(classifier):
        raise HTTPException(422, "Choose one of the listed animals")
    if not store.set_species(sighting_id, body.species):
        raise HTTPException(404, "Sighting not found")
    return store.get(sighting_id)


@app.delete("/api/sightings/{sighting_id}", status_code=204)
def remove(sighting_id: int):
    if not store.delete(sighting_id):
        raise HTTPException(404, "Sighting not found")


@app.get("/api/counts")
def counts():
    return store.counts()


@app.get("/api/sightings.csv")
def export():
    def safe(value):
        # Stops a spreadsheet running a name such as "=1+1" as a formula.
        return f"'{value}" if isinstance(value, str) and value[:1] in tuple("=+-@\t\r") else value

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["id", "file", "camera", "taken at", "model's guess", "confidence", "species", "checked by a person"])
    writer.writerows([safe(v) for v in s.values()] for s in store.all_sightings())
    return Response(output.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="sightings.csv"'})
