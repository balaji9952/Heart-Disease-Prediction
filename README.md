# CardioDNN - Heart Disease Prediction (Academic Mini Project)

A Flask web application with a TensorFlow/Keras Deep Neural Network (DNN). It provides a dark dashboard, patient-parameter form, prediction endpoint, and model analytics page.

## Important dataset and medical limitation

The included `dataset/heart_disease_demo.csv` contains **100 synthetic demonstration records**, generated for software testing and to make the project runnable. It is **not** a real patient dataset and must not be presented as clinical evidence. Accuracy and predictions from this dataset are not medically meaningful. This project is an academic software demonstration, not a medical device or diagnostic tool.

If your faculty requires the real dataset used in your lab implementation, replace the demo CSV with an appropriately licensed and documented real dataset, retaining the expected columns listed below, then retrain the model. Do not claim the synthetic dataset is real.

## Features

- Deep Neural Network built with TensorFlow/Keras
- StandardScaler preprocessing
- Train/test split and accuracy evaluation
- Confusion matrix
- Patient input form and prediction result
- Flask REST endpoints

## Project structure

```text
Heart-Disease-Prediction/
├── backend/
│   ├── app.py
│   └── model.py
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── dataset/
│   └── heart_disease_demo.csv
├── models/                 # generated on first run
├── requirements.txt
├── render.yaml
├── runtime.txt
└── README.md
```

## Run locally (Windows PowerShell)

Python 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python backend/app.py
```

Open http://127.0.0.1:5000

The first run trains the DNN and saves the model and scaler under `models/`. Training can take a little time.

## Run locally (Linux / WSL)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python backend/app.py
```

## API endpoints

- `GET /api/health` - service status
- `GET /api/metrics` - accuracy and confusion matrix from the held-out demo split
- `POST /api/predict` - accepts JSON containing all 13 feature values

Example request:

```json
{
  "age": 52, "sex": 1, "cp": 2, "trestbps": 130, "chol": 230,
  "fbs": 0, "restecg": 1, "thalach": 150, "exang": 0,
  "oldpeak": 1.0, "slope": 1, "ca": 0, "thal": 2
}
```

## Deploy on Render

1. Create a GitHub repository and push this project.
2. Sign in to Render and choose **New + → Web Service**.
3. Connect the GitHub repository.
4. Render can read `render.yaml`; use the build and start commands shown there.
5. Deploy and open the generated `onrender.com` URL.

TensorFlow is a large dependency. The free hosting tier may have limited memory, slow cold starts, or build/runtime constraints. If deployment fails due to resource limits, use a paid instance or deploy the frontend and model API separately.

## GitHub upload

```bash
git init
git add .
git commit -m "Initial commit: Heart Disease Prediction DNN"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/Heart-Disease-Prediction.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.

## Feature column definitions

`sex`: 0/1; `cp`: encoded chest-pain category 0-3; `fbs`: 0/1; `restecg`: 0-2; `exang`: 0/1; `slope`: 0-2; `ca`: 0-3; `thal`: 0-3. These are compact categorical encodings for an educational form, not a substitute for clinical interpretation.
