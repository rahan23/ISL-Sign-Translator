# Real-Time Sign Language Translator

This project is a full-stack sign language translation app with a FastAPI backend, browser webcam frontend, MediaPipe-based hand detection, PyTorch training pipelines, SQLite phrase history, text-to-sign playback, and speech output.

The current project supports two recognition approaches:

- `resnet18` image classification on hand crops
- `landmark_mlp` classification on MediaPipe hand landmarks

For this project, the landmark model is the recommended option because it is faster to train and more stable for live webcam inference.

## What Gets Shared To Another Laptop

For normal runtime on another laptop, you do not need to copy the full dataset or your local virtual environment.

The portable version should include:

- source code
- `requirements.txt`
- `backend/config.json`
- label files in `data/`
- the trained runtime checkpoint `models/isl_landmark_mlp.pt`

The following are not required just to run the app:

- `data/kaggle/`
- `data/cache/`
- `.venv/`
- `backend/logs/`
- `backend/sign_language.db`

This keeps the repository small enough to clone and run on another system.

## Features

- Live webcam capture in the browser
- Real-time prediction through a FastAPI backend
- MediaPipe hand detection for live inference
- Text-to-sign playback using dataset-backed image previews
- SQLite phrase storage and history
- Browser speech synthesis and optional Python TTS
- Config-driven runtime settings
- Training support for `resnet18`, `vit`, `cnn`, and `landmark_mlp`

## Project Structure

```text
project/
  backend/
    app.py
    config.json
    inference.py
    model.py
    train.py
    utils.py
  frontend/
    src/
      app.js
      index.html
      style.css
  data/
    isl_labels.json
    kaggle/
    cache/
  models/
  requirements.txt
  main.py
```

## Recommended Environment

- Windows 10/11 or Linux
- Python 3.10 or 3.11
- Webcam
- 8 GB RAM minimum
- GPU optional, CPU supported

## Clone And Set Up On Another System

1. Clone the repository:

```bash
git clone <your-github-repo-url>
cd <your-repo-folder>
```

2. Create a virtual environment:

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run The App

Start the server:

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe main.py
```

macOS/Linux:

```bash
python main.py
```

Then open:

- [http://127.0.0.1:8000](http://127.0.0.1:8000)

If the bundled `models/isl_landmark_mlp.pt` file is present, the app can run immediately without retraining.

## Configuration

Main runtime settings are in [backend/config.json](/C:/Users/abhpv/Documents/New%20project/backend/config.json).

The most important fields are:

- `model_path`
- `labels_path`
- `architecture`
- `frame_size`
- `prediction_min_confidence`
- `smoothing_window`
- `commit_threshold`
- `gesture_gap_ms`
- `hand_detection`

For the current landmark model, use:

```json
"model_path": "models/isl_landmark_mlp.pt",
"architecture": "landmark_mlp"
```

## Dataset Setup

This project was trained against the Kaggle ISL dataset:

- [ananyaarya22/isl-data](https://www.kaggle.com/datasets/ananyaarya22/isl-data)

Expected label file:

- [data/isl_labels.json](/C:/Users/abhpv/Documents/New%20project/data/isl_labels.json)

Expected dataset folder after extraction:

```text
data/
  kaggle/
    isl-data/
      isl_dataset/
        0/
        1/
        2/
        ...
        A/
        B/
        ...
        Z/
```

### Option 1: Download With Kaggle API

1. Install the Kaggle CLI:

```bash
pip install kaggle
```

2. Add your Kaggle API token on the new system.

Windows:

- Put `kaggle.json` at `C:\Users\<your-user>\.kaggle\kaggle.json`

macOS/Linux:

- Put `kaggle.json` at `~/.kaggle/kaggle.json`

3. Download the dataset:

```powershell
kaggle datasets download -d ananyaarya22/isl-data -p data\kaggle
Expand-Archive -LiteralPath data\kaggle\isl-data.zip -DestinationPath data\kaggle\isl-data -Force
```

### Option 2: Manual Download

1. Open the Kaggle dataset page in a browser.
2. Download the zip manually.
3. Extract it so that `data/kaggle/isl-data/isl_dataset` exists.

## Training

## Recommended: Train The Landmark Model

This model uses MediaPipe landmarks from the dataset images and the same landmark extraction during live inference.

Windows PowerShell:

```powershell
$env:TORCH_HOME='C:\path\to\repo\models\torch-cache'
.\.venv\Scripts\python.exe -m backend.train --data-dir data/kaggle/isl-data/isl_dataset --labels data/isl_labels.json --architecture landmark_mlp --batch-size 64 --epochs 12 --learning-rate 0.001 --num-workers 0 --output models/isl_landmark_mlp.pt --crop-min-detection-confidence 0.45
```

Notes:

- `num_workers=0` is intentional for stable MediaPipe extraction on Windows
- early stopping is enabled in the trainer
- this is the currently preferred model for live webcam use

## Alternative: Train The Image Model With MediaPipe Crops

```powershell
$env:TORCH_HOME='C:\path\to\repo\models\torch-cache'
.\.venv\Scripts\python.exe -m backend.train --data-dir data/kaggle/isl-data/isl_dataset --labels data/isl_labels.json --architecture resnet18 --image-size 160 --batch-size 32 --epochs 3 --output models/isl_resnet18_mediapipe.pt --use-mediapipe-crops --crop-cache-dir data/cache/mediapipe_isl_dataset
```

Notes:

- the first run builds a MediaPipe crop cache
- later runs reuse the crop cache and become faster

## Use A Trained Model On Another System

If you already trained a model on your current machine, copy the checkpoint file to the new machine:

- `models/isl_landmark_mlp.pt`
- or `models/isl_resnet18_mediapipe.pt`

Then update [backend/config.json](/C:/Users/abhpv/Documents/New%20project/backend/config.json) so `model_path` and `architecture` match the copied checkpoint.

Example:

```json
"model_path": "models/isl_landmark_mlp.pt",
"architecture": "landmark_mlp"
```

If you do not want to retrain on the new system, this is the easiest path.

For this repository, the intended portable checkpoint is:

- `models/isl_landmark_mlp.pt`

## Library Images

The frontend library section loads example images from the dataset directories. On first startup, the app scans candidate images and caches the selected library mapping so later startups are quieter and faster.

Generated cache file:

- `data/kaggle/isl-data/isl_dataset_library_assets.json`

## API Endpoints

- `GET /api/health`
- `POST /api/predict`
- `POST /api/text-to-sign`
- `POST /api/speak`
- `POST /api/sessions/finalize`
- `POST /api/sessions/reset`
- `GET /api/history`
- `GET /api/library`

## Troubleshooting

## Repeated MediaPipe Warnings

If you see repeated messages about `inference_feedback_manager.cc`, they are MediaPipe runtime warnings. The app already suppresses most of them, and the remaining ones are usually harmless.

## Webcam Shows `Error`

- stop any old Python processes
- restart the app
- refresh the browser with `Ctrl+F5`

Windows PowerShell:

```powershell
Get-Process python,pythonw -ErrorAction SilentlyContinue | Stop-Process -Force
.\.venv\Scripts\python.exe main.py
```

## Predictions Feel Wrong

- check that `backend/config.json` points to the intended model
- test with plain background and good lighting
- keep one hand centered in frame
- tune `prediction_min_confidence`, `smoothing_window`, and `commit_threshold`

## Notes For GitHub

If you plan to upload this project to GitHub:

- commit the source code and configuration files
- avoid committing very large dataset folders
- avoid committing Kaggle credentials
- if you want to share trained checkpoints, use Git LFS or attach them as release assets

Recommended to exclude:

- `.venv/`
- `data/kaggle/`
- `data/cache/`
- `backend/sign_language.db`
- `backend/logs/`

## Current Recommended Model

The current recommended runtime model is:

- `landmark_mlp`
- checkpoint: `models/isl_landmark_mlp.pt`

This was added because the image model showed unstable live behavior and a strong bias toward some classes during webcam testing.
