"""Train with a per-player, perceptual-hash grouped holdout."""
import hashlib
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from src.faces import FaceEncoder

ROOT = Path(__file__).resolve().parent


def perceptual_hash(image):
    gray = ImageOps.exif_transpose(image).convert("L").resize((32, 32))
    low = cv2.dct(np.asarray(gray, dtype=np.float32))[:8, :8].flatten()[1:]
    return low > np.median(low)


def grouped_split(labels, hashes):
    rng = np.random.default_rng(42)
    train, test = [], []
    for name in sorted(set(labels)):
        indices = [i for i, label in enumerate(labels) if label == name]
        parent = {i: i for i in indices}

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for pos, i in enumerate(indices):
            for j in indices[:pos]:
                if np.count_nonzero(hashes[i] != hashes[j]) <= 10:
                    parent[root(i)] = root(j)
        groups = {}
        for i in indices:
            groups.setdefault(root(i), []).append(i)
        groups = list(groups.values())
        if len(groups) < 2:
            raise ValueError(f"{name} needs at least two distinct image groups.")
        rng.shuffle(groups)
        chosen = []
        while len(chosen) < max(1, round(len(indices) * 0.25)) and len(groups) > 1:
            chosen.extend(groups.pop())
        test.extend(chosen)
        train.extend(i for group in groups for i in group)
    return np.asarray(train), np.asarray(test)


def main():
    encoder = FaceEncoder()
    features, labels, files, hashes = [], [], [], []
    seen = set()
    skipped = 0
    for path in sorted((ROOT / "data/players").glob("*/*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            skipped += 1
            continue
        try:
            with Image.open(path) as image:
                feature, _ = encoder.encode(image)
                image_hash = perceptual_hash(image)
            features.append(feature)
            hashes.append(image_hash)
            labels.append(path.parent.name)
            files.append(str(path.relative_to(ROOT)))
            seen.add(digest)
        except (ValueError, OSError):
            skipped += 1
    X, y = np.asarray(features), np.asarray(labels)
    names = np.unique(y)
    if len(names) < 2:
        raise SystemExit("At least two players with usable images are required.")
    train, test = grouped_split(labels, hashes)
    model = SVC(kernel="linear", C=10, probability=True, random_state=42)
    with threadpool_limits(limits=2):
        model.fit(X[train], y[train])
        predicted = model.classes_[np.argmax(model.predict_proba(X[test]), axis=1)]
    report = {
        "accuracy": float(accuracy_score(y[test], predicted)),
        "train_images": len(train), "test_images": len(test), "skipped_images": skipped,
        "backend": encoder.backend, "players": names.tolist(),
        "split": "Per-player pHash groups (Hamming distance <= 10), seed 42",
        "confusion_matrix": confusion_matrix(y[test], predicted, labels=names).tolist(),
        "classification_report": classification_report(y[test], predicted, labels=names, output_dict=True, zero_division=0),
        "test_files": [files[i] for i in test],
    }
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    joblib.dump({"model": model, "players": names.tolist(),
                 "reference_features": X[train], "reference_labels": y[train]},
                ROOT / "models/player_model.joblib")
    (ROOT / "reports/evaluation.json").write_text(json.dumps(report, indent=2))
    print(f"Grouped holdout accuracy: {report['accuracy']:.1%} ({len(test)} images)")
    print(f"Training: {len(train)} | Skipped: {skipped}")


if __name__ == "__main__":
    main()
