"""Scores that do not need PyTorch, so they are easy to test."""
import numpy as np

TARGET_ACCURACY = 0.90


def score(probabilities: np.ndarray, labels: np.ndarray, classes: list[str], threshold: float) -> dict:
    predicted, confidence = probabilities.argmax(1), probabilities.max(1)
    right, sure = predicted == labels, confidence >= threshold
    per_class = {
        name: {"photos": int((labels == i).sum()), "found_percent": round(100 * float(right[labels == i].mean()), 1)}
        for i, name in enumerate(classes) if (labels == i).any()
    }
    mistakes = {}
    for truth, guess in zip(labels[~right], predicted[~right]):
        key = f"{classes[truth]} called {classes[guess]}"
        mistakes[key] = mistakes.get(key, 0) + 1
    return {
        "photos": len(labels),
        "accuracy_percent": round(100 * float(right.mean()), 1),
        # The mean over species, so common animals do not hide poor results on rare ones.
        "balanced_accuracy_percent": round(float(np.mean([c["found_percent"] for c in per_class.values()])), 1),
        "answered_percent": round(100 * float(sure.mean()), 1),
        "accuracy_when_answered_percent": round(100 * float(right[sure].mean()), 1) if sure.any() else None,
        "per_class": per_class,
        "top_mistakes": dict(sorted(mistakes.items(), key=lambda m: -m[1])[:5]),
    }


def choose_threshold(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """The lowest confidence at which the answers reach the target accuracy."""
    right, confidence = probabilities.argmax(1) == labels, probabilities.max(1)
    for percent in range(30, 100):
        threshold = percent / 100
        sure = confidence >= threshold
        if sure.any() and right[sure].mean() >= TARGET_ACCURACY:
            return threshold
    return 0.99
