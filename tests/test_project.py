import json
from pathlib import Path
import unittest
from PIL import Image
from src.faces import FaceEncoder
from src.predict import load_model, predict, predict_team, annotate

ROOT = Path(__file__).resolve().parents[1]


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = FaceEncoder()
        cls.bundle = load_model()

    def test_blank_image_rejected(self):
        with self.assertRaisesRegex(ValueError, "No clear face"):
            predict(Image.new("RGB", (400, 400), "white"), self.bundle, self.encoder)

    def test_holdout_prediction(self):
        report = json.loads((ROOT / "reports/evaluation.json").read_text())
        path = ROOT / report["test_files"][0]
        with Image.open(path) as image:
            result = predict(image, self.bundle, self.encoder)
        self.assertEqual(result["label"], path.parent.name)
        self.assertEqual(len(result["ranked"]), 3)
        self.assertTrue(result["accepted"])

    def test_team_demo(self):
        with Image.open(ROOT / "examples/team_demo.png") as image:
            results, count = predict_team(image, self.bundle, self.encoder)
            self.assertEqual(count, 4)
            self.assertEqual(len(results), 4)
            self.assertEqual({r["label"] for r in results},
                             {"Virat Kohli", "Rohit Sharma", "Jasprit Bumrah", "Smriti Mandhana"})
            self.assertEqual(annotate(image, results).size, image.size)
            with self.assertRaisesRegex(ValueError, "Multiple faces"):
                predict(image, self.bundle, self.encoder)

    def test_empty_team_photo(self):
        results, count = predict_team(Image.new("RGB", (400, 400), "white"), self.bundle, self.encoder)
        self.assertEqual((results, count), ([], 0))

    def test_report_files_exist(self):
        report = json.loads((ROOT / "reports/evaluation.json").read_text())
        self.assertTrue(all((ROOT / p).is_file() for p in report["test_files"]))


if __name__ == "__main__":
    unittest.main()
