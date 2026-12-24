# WildTrack AI

[![CI](https://github.com/Vinaykumar2113/Wildtrack-Ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Vinaykumar2113/Wildtrack-Ai/actions/workflows/ci.yml)

Identifies animals in camera-trap photos with a CNN, and asks a person when it is not sure.

![Six photos in the app: two identified, and four waiting for a person to check](docs/screenshot.png)

## Results

Tested once on photos that were not used in training:

| Measure | Cameras seen in training | New cameras |
| --- | --- | --- |
| Photos tested | 14646 | 21488 |
| Accuracy | 73.0% | 51.8% |
| Balanced accuracy (mean over classes) | 63.3% | 40.9% |
| Photos it was sure enough to answer | 71.9% | 39.0% |
| Accuracy on those | 83.7% | 77.1% |

<details><summary>Results for each class</summary>

| Class | Training photos | Seen cameras | New cameras |
| --- | --- | --- | --- |
| opossum | 2726 | 76.3% of 4524 | 65.2% of 5504 |
| rabbit | 2443 | 66.6% of 1757 | 32.4% of 843 |
| coyote | 1403 | 66.8% of 1326 | 37.5% of 2249 |
| cat | 1287 | 72.0% of 1632 | 22.0% of 1418 |
| squirrel | 1249 | 53.0% of 659 | 50.1% of 1050 |
| raccoon | 1027 | 84.4% of 1047 | 49.6% of 5469 |
| dog | 820 | 62.4% of 845 | 65.8% of 888 |
| bobcat | 785 | 83.9% of 897 | 39.2% of 2329 |
| car | 668 | 99.4% of 791 | 99.2% of 1113 |
| bird | 484 | 63.0% of 573 | 39.3% of 224 |
| rodent | 375 | 49.8% of 233 | 0.0% of 58 |
| skunk | 229 | 82.5% of 194 | 57.9% of 328 |
| deer | 42 | 39.5% of 162 | none |
| fox | 5 | 50.0% of 2 | 0.0% of 1 |
| badger | 3 | 0.0% of 4 | 14.3% of 14 |

</details>

- **It is much weaker on new cameras:** 52% right, against 73% on cameras it trained on. It partly learned the places, not only the animals. This is a known problem with camera-trap models, and the reason for testing on new cameras.
- **Its confidence helps, but not enough.** I aimed for 90% accuracy on the photos it answers alone. It reached 84% on seen cameras and 77% on new ones, so a person should still check them.
- **Rare animals are mostly guesses.** There were only 3 badger, 5 fox and 42 deer photos to learn from.

## How it works

1. You upload photos from a wildlife camera on a web page.
2. A MobileNetV3 network names the animal and says how sure it is.
3. If it is not sure enough, the photo waits for you to choose.
4. The app counts the animals seen at each camera. You can download the list as a CSV file.

## Data

The model is trained on [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps), using the CCT20 benchmark set. The photos are split by camera, so the final test uses **cameras the model has never seen**. That is harder than a random split, and closer to real use.

## Limits

- It cannot tell when a photo is empty, because the training photos all contain an animal or a car. A person can mark those.
- It knows 14 kinds of animal, from cameras in the American Southwest.
- It names one animal per photo and does not count how many there are.

**What I would try next:** find the animal first with a detector and classify only that part of the photo, so the background matters less, and train on more cameras.

## Run it

You need Python 3.12 or newer.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn wildtrack.app:app
```

Open http://localhost:8000 and try the photos in `examples/`. Run the tests with `pytest`.

There are no user accounts, so run it on your own computer or put it behind a login.

## Train it

On GitHub: Actions > Train > Run workflow. It takes about 2 hours without a GPU, and the result goes to the `trained-model` branch. It fine-tunes a MobileNetV3 that was first trained on ImageNet.

## Credit

Beery, Van Horn and Perona, "Recognition in Terra Incognita", ECCV 2018. The training and example photos are under the Community Data License Agreement (permissive).
