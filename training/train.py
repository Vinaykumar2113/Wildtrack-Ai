#!/usr/bin/env python3
"""Train the species classifier and score it on cameras it has never seen.

Usage: python -m training.train DATA_FOLDER [--epochs 8] [--limit 200]
DATA_FOLDER holds the unpacked CCT20 photos and annotations. Runs on a CPU.
"""
import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from training.evaluate import choose_threshold, score
from training.prepare import SPLITS, read_split, save_small_copies
from wildtrack.image import HEIGHT, WIDTH, to_array

SEED = 7
ROOT = Path(__file__).resolve().parent.parent


class Photos(Dataset):
    def __init__(self, folder, items, classes, augment=False):
        self.folder, self.items = folder, items
        self.index = {name: i for i, name in enumerate(classes)}
        self.augment = transforms.Compose([
            transforms.RandomResizedCrop((HEIGHT, WIDTH), scale=(0.5, 1), ratio=(1.1, 1.6)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.4, 0.4, 0.3, 0.05),
            transforms.RandomGrayscale(0.3),  # night photos are grey
        ]) if augment else None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, label = self.items[i]
        with Image.open(self.folder / name) as file:
            image = file.convert("RGB")
        if self.augment:
            image = self.augment(image)
        return torch.from_numpy(to_array(image)), self.index[label]


def predict(model, dataset):
    model.eval()
    outputs, labels = [], []
    with torch.inference_mode():
        for images, targets in DataLoader(dataset, batch_size=64, num_workers=4):
            outputs.append(model(images).softmax(1).numpy())
            labels.append(targets.numpy())
    return np.concatenate(outputs), np.concatenate(labels)


def write_summary(results, path):
    cis, trans = results["cis_test"], results["trans_test"]
    rows = [
        ("Photos tested", "photos", ""),
        ("Accuracy", "accuracy_percent", "%"),
        ("Balanced accuracy (mean over classes)", "balanced_accuracy_percent", "%"),
        ("Photos it was sure enough to answer", "answered_percent", "%"),
        ("Accuracy on those", "accuracy_when_answered_percent", "%"),
    ]
    text = ["| Measure | Cameras seen in training | New cameras |", "| --- | --- | --- |"]
    text += [f"| {label} | {cis[key]}{unit} | {trans[key]}{unit} |" for label, key, unit in rows]
    text += ["", "Share of each class found:", "", "| Class | Training photos | Seen cameras | New cameras |", "| --- | --- | --- | --- |"]
    for name, count in sorted(results["training_photos"].items(), key=lambda c: -c[1]):
        cells = [f"{s['per_class'][name]['found_percent']}% of {s['per_class'][name]['photos']}" if name in s["per_class"] else "none" for s in (cis, trans)]
        text.append(f"| {name} | {count} | {cells[0]} | {cells[1]} |")
    path.write_text("\n".join(text) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--limit", type=int, help="photos per split, for a quick check")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)

    splits = {s: read_split(args.data, s) for s in SPLITS}
    if args.limit:
        splits = {s: random.sample(items, min(args.limit, len(items))) for s, items in splits.items()}
    classes = sorted({label for _, label in splits["train"]})
    # A class with no training photos cannot be learned, so it is not scored.
    splits = {s: [i for i in items if i[1] in classes] for s, items in splits.items()}
    images = next(args.data.rglob(splits["train"][0][0])).parent
    small = args.data / "small"
    readable = save_small_copies(images, small, sorted({n for items in splits.values() for n, _ in items}))
    splits = {s: [i for i in items if i[0] in readable] for s, items in splits.items()}
    print({s: len(items) for s, items in splits.items()}, classes, flush=True)

    counts = {c: sum(label == c for _, label in splits["train"]) for c in classes}
    weights = torch.tensor([counts[c] ** -0.5 for c in classes], dtype=torch.float32)
    loss_of = nn.CrossEntropyLoss(weights / weights.mean(), label_smoothing=0.05)

    model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    loader = DataLoader(Photos(small, splits["train"], classes, augment=True), batch_size=32, shuffle=True,
                        num_workers=4, drop_last=True, persistent_workers=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=args.epochs * len(loader))

    validation = [Photos(small, splits[s], classes) for s in ("cis_val", "trans_val")]
    best, best_score, history = None, -1.0, []
    for epoch in range(1, args.epochs + 1):
        started, losses = time.time(), []
        model.train()
        for batch, targets in loader:
            optimizer.zero_grad()
            loss = loss_of(model(batch), targets)
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
        checks = [predict(model, v) for v in validation]
        accuracy = [float((p.argmax(1) == y).mean()) for p, y in checks]
        history.append({"epoch": epoch, "loss": round(float(np.mean(losses)), 3),
                        "cis_val": round(100 * accuracy[0], 1), "trans_val": round(100 * accuracy[1], 1)})
        print(history[-1], f"{time.time() - started:.0f}s", flush=True)
        # Keep the epoch that does best on seen and new cameras together.
        if np.mean(accuracy) > best_score:
            best_score = np.mean(accuracy)
            best = {k: v.clone() for k, v in model.state_dict().items()}
            threshold = choose_threshold(np.concatenate([c[0] for c in checks]), np.concatenate([c[1] for c in checks]))
    model.load_state_dict(best)

    # The test photos are used once, after every choice has been made.
    results = {"classes": classes, "threshold": threshold, "seed": SEED, "training_photos": counts, "history": history}
    for split in ("cis_test", "trans_test"):
        results[split] = score(*predict(model, Photos(small, splits[split], classes)), classes, threshold)

    folder = args.out / "model"
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    example = torch.stack([Photos(small, splits["trans_test"], classes)[i][0] for i in range(8)])
    network = nn.Sequential(model, nn.Softmax(1)).eval()
    torch.onnx.export(network, example, folder / "wildtrack.onnx", input_names=["photos"], output_names=["probabilities"],
                      dynamic_axes={"photos": {0: "n"}, "probabilities": {0: "n"}}, opset_version=17)
    import onnxruntime

    session = onnxruntime.InferenceSession(folder / "wildtrack.onnx", providers=["CPUExecutionProvider"])
    exported = session.run(None, {"photos": example.numpy()})[0]
    np.testing.assert_allclose(exported, network(example).detach().numpy(), atol=1e-3)

    (folder / "labels.json").write_text(json.dumps({"classes": classes, "threshold": threshold}, indent=2) + "\n")
    (folder / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    write_summary(results, folder / "results.md")
    print((folder / "results.md").read_text())

    # Six photos from new cameras for the demo: picked at random, not by how well the model did.
    samples = args.out / "examples"
    samples.mkdir(exist_ok=True)
    animals = [i for i in splits["trans_test"] if i[1] not in ("empty", "car")]
    chosen = {}
    for name, label in random.sample(animals, len(animals)):
        chosen.setdefault(label, name)
        if len(chosen) == 6:
            break
    for label, name in chosen.items():
        shutil.copy(images / name, samples / f"{label}.jpg")


if __name__ == "__main__":
    main()
