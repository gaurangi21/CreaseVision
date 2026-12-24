# CreaseVision

**CreaseVision** is a computer vision project that identifies selected Indian cricket players in portrait and group photos. Its Streamlit dashboard can analyze one face or scan a team image for several faces at once.

## Features

- Identify a player from a single portrait and show the top three suggestions.
- Detect and number faces in group photos, up to 20, then show a player suggestion for each face.
- Download a copy of the team photo with detected face boxes.
- Flag low similarity matches for human review.
- Browse the player image library and model evaluation report.
- Try the team scanner with a four-player demo image.

The current classifier covers Hardik Pandya, Jasprit Bumrah, KL Rahul, MS Dhoni, Ravindra Jadeja, Rishabh Pant, Rohit Sharma, Shubman Gill, Smriti Mandhana and Virat Kohli.

## How it works

1. OpenCV YuNet detects faces in the image.
2. OpenCV SFace aligns each face and converts it into a numeric feature vector called an embedding.
3. A trained linear Support Vector Machine (SVM) compares the embedding against the selected players.
4. CreaseVision displays the leading suggestions and checks the best match against a similarity threshold.

SVM scores and similarity values are model signals. They are not calibrated probabilities or guarantees of identity. CreaseVision is an educational demonstration and should not be the sole basis for identifying a person.

## Run on macOS after preparing the assets

Use Python 3.11 to 3.13. Open Terminal in this project folder and run:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Open the local address shown in Terminal, usually http://localhost:8501. If that port is busy, run:

    python -m streamlit run app.py --server.port 8502

## Prepare a GitHub source checkout

The public repository includes the YuNet and SFace model files, but not the Kaggle player photos or trained player classifier. Download and prepare the player data first:

1. Download the [Indian Cricketers Dataset from Kaggle](https://www.kaggle.com/datasets/aviratgupta/indian-cricketers-dataset) and note the ZIP file path.
2. Create and activate the virtual environment, then install the requirements using the commands above.
3. From this project folder, extract the selected images, train the classifier and create the demo collage. The model download command checks that both OpenCV models are present:

    python tools/download_models.py
    python tools/extract_subset.py "/path/to/indian-cricketers-dataset.zip"
    python train.py
    python tools/make_demo.py
    python -m streamlit run app.py

Replace the ZIP path with the location of your downloaded archive. Downloads require internet access and disk space. The generated model and player assets must be present locally before the app can run.

## Try the dashboard

1. Choose **Player identification** and upload a JPG, PNG or WebP with one clear face. Select **Identify player**.
2. Choose **Team photo scan** to upload a group photo or use the demo collage.
3. Review the numbered faces, suggested players and similarity values. Download the annotated image if useful.
4. Open **Player library** to browse sample photos or **Model report** to view evaluation details.

## Training data and evaluation

The image subset is based on the [Indian Cricketers Dataset](https://www.kaggle.com/datasets/aviratgupta/indian-cricketers-dataset) by Avirat Gupta. The project documentation lists the source dataset as CC0. Check its terms and image rights before redistributing photos.

The local sample uses 245 source images across ten players. Training skips images without exactly one detected face and exact duplicates. The training script groups visually similar images using perceptual hashes before its holdout split. This reduces some duplicate leakage, but cannot rule it out.

Training generates the evaluation report at reports/evaluation.json. The current local run reports 100% accuracy on 58 holdout images from the known players. This small, curated result does not measure performance on new photos or people outside the ten classes. Similar source images can inflate the result, and the similarity threshold is a heuristic. An unfamiliar face may still be assigned a known player's name.

To retrain after preparing the local models and data:

    python train.py
    python -m unittest discover -s tests -v

## Technologies

- Python and Streamlit for the application
- OpenCV YuNet for face detection
- OpenCV SFace for face alignment and embeddings
- scikit-learn SVM for player classification
- Pillow, NumPy and Joblib for image handling and model storage

The pretrained YuNet and SFace ONNX models come from [OpenCV Zoo](https://github.com/opencv/opencv_zoo). Their license files are included under models/vision.

## Project structure

    app.py                   Streamlit dashboard
    train.py                 SVM training and holdout evaluation
    src/faces.py             YuNet detection and SFace feature extraction
    src/predict.py           Player ranking and team-photo annotation
    data/players/            Local player image subset
    models/vision/           YuNet and SFace ONNX models
    models/player_model.joblib
    reports/evaluation.json  Saved evaluation results
    tools/                   Model download and data preparation scripts
    examples/team_demo.png   Generated four-player demo collage
    tests/                   Project tests
