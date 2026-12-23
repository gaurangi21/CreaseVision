# Indian Cricket Team Member Face Identification

**CreaseVision** is a local computer vision dashboard that identifies a selected set of Indian cricket players from individual portraits and team photographs.

## What is included

- Single-portrait identification with the top three model scores
- Team photo scanning for up to 20 faces, with numbered boxes, per-face suggestions and a downloadable annotated image
- A four-player demo collage for trying the team scanner
- Face detection and alignment using OpenCV YuNet
- Pretrained SFace facial embeddings and a trained linear SVM classifier
- A similarity threshold that flags weak matches for review
- A player image library and a holdout evaluation report
- Ten selected player classes after local training

## Run on macOS

Open Terminal in this folder and run each command separately.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Complete the dataset setup below before starting the app. Open the local URL printed by Streamlit, usually http://localhost:8501. If the port is busy, use

```bash
python -m streamlit run app.py --server.port 8502
```

Python 3.11–3.13 is recommended. The bundled model was trained using scikit-learn 1.8.0. The first dependency installation requires internet access. Model files are bundled for local inference.

## Try it

1. Choose **Player identification**.
2. Upload a JPG, PNG or WebP with one clear face, or choose **Held-out example**.
3. Select **Identify player** to see the predicted name, aligned face, top model scores and similarity.
4. Choose **Team photo scan** to upload a group photo or scan the demo collage.
5. Open **Player library** to browse the selected images or **Model report** to inspect evaluation results.

## Data and training

Source data is the [Indian Cricketers Dataset on Kaggle](https://www.kaggle.com/datasets/aviratgupta/indian-cricketers-dataset) by Avirat Gupta. Kaggle lists the dataset as CC0. Check image rights before redistributing or publishing photos.

This repository excludes the player photographs and trained classifier. Download the Kaggle ZIP and run the setup commands below to generate local assets. The project uses a subset of 245 source images across ten players. Images without exactly one detected face and exact duplicates are skipped. The training script groups visually similar images within each player using perceptual hashes before splitting. This reduces some duplicate leakage, but cannot rule it out.

To retrain with the included images

```bash
python train.py
python -m unittest discover -s tests
```

To recreate the subset from the original archive

```bash
python tools/extract_subset.py /path/to/archive.zip
```

## Results and limitations

See `reports/evaluation.json` for the actual split, confusion matrix and per-player metrics. The evaluation contains only known players and a small curated sample. High holdout accuracy may reflect similar source photographs and does not establish accuracy on new photos. The similarity floor of 0.45 is a heuristic, and the SVM scores are not guarantees. Unfamiliar faces may still be misidentified. Use the app for educational demonstrations with permission.

## Model credits

The pretrained [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) and [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) ONNX models come from OpenCV Zoo. Their MIT and Apache 2.0 licenses are included in `models/vision`.

## Files

```
app.py                 Streamlit dashboard
train.py               Training and grouped evaluation
src/faces.py           Detection and embedding extraction
src/predict.py         Classification, team scanning and image annotation
data/players/          Selected player images
models/vision/         Pretrained OpenCV models and licenses
models/player_model.joblib
reports/evaluation.json
tools/extract_subset.py
examples/team_demo.png  Four-portrait demo collage
tests/test_project.py
```

## Setup from a source-only GitHub checkout

If the repository does not include the trained assets, first download the
[Indian Cricketers Dataset](https://www.kaggle.com/datasets/aviratgupta/indian-cricketers-dataset)
from Kaggle. After installing the requirements in the virtual environment, run

```bash
python tools/download_models.py
python tools/extract_subset.py /path/to/archive.zip
python train.py
python tools/make_demo.py
python -m streamlit run app.py
```

Replace `/path/to/archive.zip` with the location of your downloaded ZIP.
The player images and trained face embeddings are generated locally.
