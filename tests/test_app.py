import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from wildtrack.app import app, get_classifier


class FakeClassifier:
    """Stands in for the model, so these tests check the app and not the predictions."""

    classes, threshold = ["bobcat", "coyote"], 0.8
    answer = ("coyote", 0.95)

    def predict(self, image):
        image.load()
        return self.answer


@pytest.fixture
def model():
    return FakeClassifier()


@pytest.fixture
def client(model, tmp_path, monkeypatch):
    monkeypatch.setenv("WILDTRACK_DB", str(tmp_path / "test.db"))
    app.dependency_overrides[get_classifier] = lambda: model
    yield TestClient(app)
    app.dependency_overrides.clear()


def photo(taken=None):
    exif = Image.Exif()
    if taken:
        exif.get_ifd(0x8769)[0x9003] = taken
    buffer = io.BytesIO()
    Image.new("RGB", (800, 600), "green").save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


def upload(client, data=None, camera="North", name="a.jpg"):
    return client.post("/api/sightings", data={"camera": camera}, files={"file": (name, data or photo())})


def test_sure_answers_are_counted(client):
    body = upload(client, photo("2026:12:01 21:15:00")).json()
    assert body["species"] == "coyote" and body["taken_at"] == "2026-12-01 21:15:00"
    assert client.get("/api/counts").json() == [
        {"species": "coyote", "camera": "North", "photos": 1, "last_seen": "2026-12-01 21:15:00"}
    ]


def test_unsure_answers_wait_for_a_person(client, model):
    model.answer = ("coyote", 0.5)
    sighting = upload(client).json()
    assert sighting["species"] is None and client.get("/api/counts").json() == []
    fixed = client.put(f"/api/sightings/{sighting['id']}", json={"species": "bobcat"}).json()
    assert fixed["species"] == "bobcat" and fixed["checked"] == 1 and fixed["predicted"] == "coyote"
    assert client.get("/api/counts").json()[0]["species"] == "bobcat"


def test_a_person_can_mark_a_photo_empty(client):
    sighting = upload(client).json()["id"]
    assert "empty" in client.get("/api/classes").json()
    assert client.put(f"/api/sightings/{sighting}", json={"species": "empty"}).status_code == 200
    assert client.get("/api/counts").json() == []


def test_bad_input(client):
    assert upload(client, b"not a photo").status_code == 422
    assert upload(client, b"x" * (15 * 1024 * 1024 + 1)).status_code == 413
    sighting = upload(client).json()["id"]
    assert client.put(f"/api/sightings/{sighting}", json={"species": "dragon"}).status_code == 422
    assert client.put("/api/sightings/999", json={"species": "bobcat"}).status_code == 404


def test_photo_and_delete(client):
    url = f"/api/sightings/{upload(client).json()['id']}"
    assert client.get(f"{url}/photo").headers["content-type"] == "image/jpeg"
    assert client.delete(url).status_code == 204
    assert client.get(f"{url}/photo").status_code == 404


def test_csv_does_not_run_formulas(client):
    upload(client, camera="=1+1")
    assert ",'=1+1," in client.get("/api/sightings.csv").text


def test_page_loads(client):
    assert "WildTrack AI" in client.get("/").text
