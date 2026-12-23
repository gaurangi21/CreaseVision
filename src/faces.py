"""Face detection, alignment and pretrained SFace feature extraction."""
from pathlib import Path
from threading import Lock
import cv2
import numpy as np
from PIL import ImageOps

ROOT = Path(__file__).resolve().parents[1]
VISION = ROOT / "models/vision"


class FaceEncoder:
    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            str(VISION / "face_detection_yunet.onnx"), "", (320, 320),
            score_threshold=0.8, nms_threshold=0.3, top_k=100)
        self.recognizer = cv2.FaceRecognizerSF.create(str(VISION / "face_recognition_sface.onnx"), "")
        self.backend = "YuNet + SFace"
        self.lock = Lock()

    def _detect(self, image, max_side=1000):
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        scale = min(1.0, max_side / max(w, h))
        if scale < 1:
            bgr = cv2.resize(bgr, (max(1, int(w*scale)), max(1, int(h*scale))))
        h, w = bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(bgr)
        return bgr, ([] if faces is None else faces), w, h

    def _extract(self, bgr, face):
        aligned = self.recognizer.alignCrop(bgr, face)
        feature = self.recognizer.feature(aligned).flatten().astype(np.float32)
        feature /= max(float(np.linalg.norm(feature)), 1e-8)
        return feature, cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)

    def encode(self, image):
        with self.lock:
            bgr, faces, _, _ = self._detect(image)
            if not len(faces):
                raise ValueError("No clear face detected. Try a front-facing photo.")
            if len(faces) != 1:
                raise ValueError("Multiple faces detected. Use Team photo scan for this image.")
            return self._extract(bgr, faces[0])

    def encode_many(self, image, limit=20):
        """Return normalized boxes and embeddings, ordered left to right."""
        with self.lock:
            bgr, faces, w, h = self._detect(image, max_side=1400)
            faces = sorted(faces, key=lambda f: float(f[0]))
            results = []
            for face in faces[:limit]:
                x, y, bw, bh = map(float, face[:4])
                box = (max(0, x/w), max(0, y/h), min(1, (x+bw)/w), min(1, (y+bh)/h))
                feature, aligned = self._extract(bgr, face)
                results.append({"box": box, "feature": feature, "aligned": aligned,
                                "detection_score": float(face[-1])})
            return results, len(faces)

    def close(self):
        pass
