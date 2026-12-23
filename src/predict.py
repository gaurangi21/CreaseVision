"""Rank known players and flag weak matches for review."""
from pathlib import Path
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SIMILARITY_FLOOR = 0.45


def load_model():
    return joblib.load(ROOT / "models/player_model.joblib")


def rank_feature(feature, bundle):
    model = bundle["model"]
    probabilities = model.predict_proba(feature.reshape(1, -1))[0]
    order = np.argsort(probabilities)[::-1]
    ranked = [(str(model.classes_[i]), float(probabilities[i])) for i in order[:3]]
    label = ranked[0][0]
    mask = bundle["reference_labels"] == label
    similarity = float(np.max(bundle["reference_features"][mask] @ feature))
    return {"label": label, "ranked": ranked, "similarity": similarity,
            "accepted": similarity >= SIMILARITY_FLOOR}


def predict(image, bundle, encoder):
    feature, aligned = encoder.encode(image)
    return {**rank_feature(feature, bundle), "aligned": aligned}


def predict_team(image, bundle, encoder):
    faces, count = encoder.encode_many(image)
    results = []
    for i, face in enumerate(faces, 1):
        results.append({**rank_feature(face["feature"], bundle), "box": face["box"],
                        "aligned": face["aligned"], "number": i})
    return results, count


def annotate(image, results):
    canvas = ImageOps.exif_transpose(image).convert("RGB")
    canvas.thumbnail((1600, 1600))
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    size = max(18, min(42, w // 28))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        font = ImageFont.load_default(size=size)
    for result in results:
        x1, y1, x2, y2 = result["box"]
        box = (int(x1*w), int(y1*h), int(x2*w), int(y2*h))
        color = "#27d5ae" if result["accepted"] else "#ffb454"
        draw.rounded_rectangle(box, radius=5, outline=color, width=max(2, w//250))
        label = str(result["number"])
        tx, ty = box[0], max(0, box[1]-size-10)
        draw.rounded_rectangle((tx, ty, tx+size+10, ty+size+10), radius=5, fill=color)
        draw.text((tx+5, ty+3), label, font=font, fill="#102333")
    return canvas
