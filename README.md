# CreaseVision

## Indian Cricket Player Face Identification

CreaseVision is an educational computer vision application for identifying a limited set of Indian cricketers from photos. It provides a Streamlit dashboard for single portraits and group photos. The project combines face detection, face alignment, facial feature embeddings, and a supervised classifier.

> CreaseVision suggests which of its ten known players most resembles a detected face. It does not verify a person's identity. Use photos only with permission and treat every result as something to review.

## Contents

- [Project overview](#project-overview)
- [Features](#features)
- [Technologies](#technologies)
- [How the system works](#how-the-system-works)
- [Prepare and run](#prepare-and-run)
- [Use the dashboard](#use-the-dashboard)
- [Training and evaluation](#training-and-evaluation)
- [Project structure](#project-structure)
- [Advantages](#advantages)
- [Data and model credits](#data-and-model-credits)

## Project overview

**Project title:** Indian Cricket Team Member Face Identification

**Project name:** CreaseVision

**Domain:** Artificial Intelligence and Machine Learning (AIML), computer vision

**Problem addressed:** Reviewing photos manually to identify known players can take time, especially when a group image contains several faces. This project demonstrates a workflow that detects faces in a picture and ranks them against a small, trained set of player classes.

**Scope:** The current model recognizes only ten classes: Hardik Pandya, Jasprit Bumrah, KL Rahul, MS Dhoni, Ravindra Jadeja, Rishabh Pant, Rohit Sharma, Shubman Gill, Smriti Mandhana, and Virat Kohli. It does not discover or identify arbitrary people.

## Features

### Player identification

Upload a JPG, JPEG, PNG, or WebP portrait. The app requires exactly one detectable face, aligns it, and shows the top three player suggestions. It displays the SVM model scores and the closest reference embedding similarity. A low similarity result is flagged for review.

### Team photo scan

Upload a group photo or choose the included four-portrait demo collage. The app detects faces, orders them from left to right, and processes up to 20. It displays numbered boxes on the image and a separate card for each face with its aligned crop, suggested player, similarity, and top model score. The annotated image can be downloaded as a PNG.

### Player library

Browse the local reference photos for each supported player. The gallery reflects the selected image set available on the computer running the app.

### Model report

View the saved holdout accuracy, training and test counts, per-player precision, recall, F1 score, and confusion matrix. The report is produced when the model is trained.

### Local inference

The dashboard runs the image processing and classification in the Python process hosting the app. It does not call a hosted face recognition API. If the app is deployed to a remote server, uploaded images are processed on that server.

## Technologies

| Technology | Role in CreaseVision |
| --- | --- |
| Python | Application logic, data preparation, training, and inference |
| Streamlit | Browser-based dashboard and image upload interface |
| OpenCV YuNet | Finds face locations and facial landmarks in an image |
| OpenCV SFace | Aligns a detected face and extracts its feature embedding |
| NumPy | Stores and compares numeric embeddings |
| scikit-learn SVM | Trains a linear classifier across the known player classes |
| Pillow | Opens, normalizes, crops, annotates, and exports images |
| Joblib | Saves and loads the trained SVM and reference features |
| JSON | Stores evaluation results and model report data |
| perceptual hash (pHash) | Groups visually similar images before holdout splitting |
| Kaggle | Source of the Indian Cricketers Dataset used for the selected player images |

The project uses YuNet and SFace ONNX models from OpenCV Zoo. It uses a linear support vector classifier with probability estimates. The reported SVM scores are not calibrated confidence values.

## How the system works

### Inference for one portrait

1. The recruiter or user uploads a photo in the Streamlit interface.
2. Pillow opens the image and applies its EXIF orientation.
3. YuNet searches for a face. CreaseVision asks for a clearer photo if none is detected, and directs multi-face photos to the team scanner.
4. SFace aligns and crops the face using detected landmarks, then extracts a 128-value facial feature vector. The vector is L2-normalized.
5. The SVM estimates scores for the ten known classes and returns the three highest-ranked suggestions.
6. CreaseVision compares the input embedding with training reference embeddings for the leading class. This dot product is cosine similarity because the embeddings are normalized.
7. If the best reference similarity is below 0.45, the app marks the result uncertain. This threshold is a hand-selected review heuristic.

### Inference for a team photo

1. YuNet detects faces across the group image.
2. The app sorts detections from left to right and processes at most 20 faces.
3. Each face goes through the same alignment, embedding, ranking, and similarity steps as a portrait.
4. The app draws a numbered rectangle around each processed face. Green indicates the similarity passed the review threshold, while amber indicates an uncertain result.
5. The face cards connect each number to its suggested player. The annotated image can be saved locally.

### Training pipeline

1. The extraction tool selects folders for the ten supported players from the Kaggle archive.
2. Training scans image files, removes exact duplicates by SHA-256, and uses YuNet and SFace to extract an embedding for each image containing exactly one detectable face.
3. A perceptual hash groups visually similar images within each player. Images in the same group are kept together in the split, reducing the chance that nearly identical photos appear in both training and holdout sets.
4. The script reserves roughly one quarter of each player's images as a holdout, with a fixed random seed of 42.
5. A linear SVM (C=10) trains on the remaining embeddings. The holdout predictions are used to create accuracy, per-class metrics, a confusion matrix, and a list of holdout files.
6. The trained classifier and normalized training embeddings are written to models/player_model.joblib. Metrics are written to reports/evaluation.json.

The pHash grouping reduces some duplicate leakage, but it cannot guarantee that every related source image is separated. The data and holdout set are small and curated.

## Prepare and run

Use Python 3.11 to 3.13. Clone or download this repository, then open Terminal in the project directory.

### 1. Create the Python environment

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

### 2. Prepare the model and player data

The public repository includes the YuNet and SFace model files. Player photos and the trained player classifier are generated locally and are not included in the repository.

Download the [Indian Cricketers Dataset from Kaggle](https://www.kaggle.com/datasets/aviratgupta/indian-cricketers-dataset) and save its ZIP file. Then run the following from the project directory. Replace the sample path with the actual location of your ZIP file.

    python tools/download_models.py
    python tools/extract_subset.py "/path/to/indian-cricketers-dataset.zip"
    python train.py
    python tools/make_demo.py

The extraction script expects the archive folders and names from the linked dataset. It creates data/players. Training creates models/player_model.joblib and reports/evaluation.json. The demo script creates examples/team_demo.png.

### 3. Start the dashboard

    python -m streamlit run app.py

Open the local URL printed in Terminal, usually http://localhost:8501. If the port is already in use, choose another port:

    python -m streamlit run app.py --server.port 8502

On a later session, activate the existing environment again with `source .venv/bin/activate`, then run the Streamlit command.

## Use the dashboard

1. Choose **Player identification** from the sidebar.
2. Upload a clear, front-facing photo with one face, or choose a held-out sample.
3. Select **Identify player** and review the aligned face, top three model scores, and nearest reference similarity.
4. For a group photo, choose **Team photo scan**, upload an image or choose **Demo collage**, and select **Scan team photo**.
5. Match the numbered boxes on the annotated image with the face-by-face cards. Download the PNG if needed.
6. Browse **Player library** or **Model report** from the sidebar for the sample images and evaluation summary.

## Training and evaluation

The current local dataset subset contains 245 source images for ten players. The recorded evaluation has 177 training images and 58 holdout images, with 10 images skipped. The saved holdout report currently shows 100% accuracy on those 58 images.

This score describes only one small holdout of known classes. It does not establish performance on new cameras, lighting, poses, backgrounds, or people not represented in the ten classes. Similar or repeated photos may make evaluation easier. A high SVM score can still be wrong, and an unfamiliar person may be assigned to a known player.

To retrain after preparing the images and OpenCV models:

    python train.py

To run the project tests:

    python -m unittest discover -s tests -v

The test suite uses the trained model, evaluation report, and demo collage, so prepare those assets before running it.

## Project structure

    app.py                         Streamlit user interface and page flow
    train.py                       Embedding extraction, grouped split, SVM training
    src/faces.py                   YuNet detection and SFace feature extraction
    src/predict.py                 Ranking, similarity review, team annotation
    data/players/                  Local player image subset from Kaggle
    models/vision/                 YuNet and SFace ONNX models and licenses
    models/player_model.joblib     Generated SVM and training reference embeddings
    reports/evaluation.json        Generated holdout report
    tools/download_models.py       Fetch OpenCV model files when absent
    tools/extract_subset.py        Extract selected player folders from dataset ZIP
    tools/make_demo.py             Build the four-player demo collage
    examples/team_demo.png         Generated team scan example
    tests/test_project.py          Inference and image workflow tests
    ui/theme.css                   Dashboard visual styling
    requirements.txt               Python dependencies

## Advantages

- **Faster image review:** analyzes a portrait or group photo and presents ranked player suggestions to help users review images more quickly.
- **Multiple face support:** detects and numbers several faces in one team photo, with a separate result for each face.
- **Clear visual results:** shows aligned face crops, similarity values, and an annotated group image so each suggestion is easy to locate and review.
- **Useful review signals:** provides top three model scores and flags matches below the configured similarity threshold for closer attention.
- **Local processing option:** when run on the user's own computer, face detection and matching run locally without a hosted face recognition API.
- **Readable evaluation:** includes per-player metrics and a confusion matrix to help users inspect model performance on the available holdout set.
- **Modular, reproducible workflow:** separates the dashboard, image processing, prediction, and training code, with scripts for preparing data and retraining.
- **Interactive learning experience:** combines an accessible Streamlit interface with a demo collage, player gallery, and model report.

## Data and model credits

**Dataset source:** Kaggle's [Indian Cricketers Dataset](https://www.kaggle.com/datasets/aviratgupta/indian-cricketers-dataset), published by Avirat Gupta. The project records the dataset as CC0. Review the dataset page and image rights before redistributing any photos.

**Computer vision models:** The YuNet face detection model and SFace face recognition model come from [OpenCV Zoo](https://github.com/opencv/opencv_zoo). Their license notices are included with the model files in models/vision.
