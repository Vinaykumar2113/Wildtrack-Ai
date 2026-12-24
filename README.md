# WildTrack AI

[![CI](https://github.com/Vinaykumar2113/Wildtrack-Ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Vinaykumar2113/Wildtrack-Ai/actions/workflows/ci.yml)

Identifies animals in camera-trap photos with a CNN, and asks a person when it is not sure.

> **Status:** the model is being trained. Results and the trained model will be added here when it finishes. Until then the web app starts, but cannot identify photos.

## How it works

1. You upload photos from a wildlife camera on a web page.
2. A MobileNetV3 network names the animal and says how sure it is.
3. If it is not sure enough, the photo waits for you to choose.
4. The app counts the animals seen at each camera. You can download the list as a CSV file.

## Data

The model is trained on [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps), using the CCT20 benchmark set. The photos are split by camera, so the final test uses **cameras the model has never seen**. That is harder than a random split, and closer to real use.

## Run it

You need Python 3.12 or newer.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn wildtrack.app:app
```

Open http://localhost:8000. Run the tests with `pytest`.

There are no user accounts, so run it on your own computer or put it behind a login.

## Train it

On GitHub: Actions > Train > Run workflow. The result goes to the `trained-model` branch.

## Credit

Beery, Van Horn and Perona, "Recognition in Terra Incognita", ECCV 2018. The photos are under the Community Data License Agreement (permissive).
