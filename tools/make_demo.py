"""Build a four-portrait demonstration collage from the local holdout."""
from pathlib import Path
import json
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.faces import FaceEncoder

if __name__ == "__main__":
    report = json.loads((ROOT / "reports/evaluation.json").read_text())
    encoder = FaceEncoder()
    canvas = Image.new("RGB", (640, 640), "#dce4e7")
    for i, name in enumerate(["Virat Kohli", "Rohit Sharma", "Jasprit Bumrah", "Smriti Mandhana"]):
        path = next(p for p in report["test_files"] if Path(p).parent.name == name)
        with Image.open(ROOT / path) as image:
            _, aligned = encoder.encode(image)
        canvas.paste(Image.fromarray(aligned).resize((220, 220)), ((i % 2)*320+50, (i // 2)*320+50))
    (ROOT / "examples").mkdir(exist_ok=True)
    canvas.save(ROOT / "examples/team_demo.png")
    print("Created examples/team_demo.png")
