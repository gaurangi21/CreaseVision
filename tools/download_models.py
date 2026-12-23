"""Fetch the public OpenCV Zoo models required for training and inference."""
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "models/vision"
BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
MODELS = {
    "face_detection_yunet.onnx": "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface.onnx": "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    for filename, source in MODELS.items():
        target = DEST / filename
        if not target.exists():
            temporary = target.with_suffix(".download")
            urlretrieve(f"{BASE}/{source}", temporary)
            temporary.replace(target)
        print(f"Ready: {target.name}")
