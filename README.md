# 💳 Credit Card Fraud Detection
**Intern ID:** CITS8352
**NAME:** SHREYAS
**Number of Weeks:** 4
**Project Name:** Credit Card Fraud Detection

A machine learning web app that flags potentially fraudulent credit card transactions.
Built with **scikit-learn (RandomForest + SMOTE)** for modeling and **Flask** for the web app / API.

## How it works

- Dataset: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
  (284,807 transactions, 492 fraud — highly imbalanced, features `V1`-`V28` are PCA components plus `Time` and `Amount`).
- A synthetic fallback dataset (`data/creditcard_synthetic.csv`) is included and auto-generated so the
  pipeline runs end-to-end even without downloading the real 150MB file.
- **SMOTE** oversampling handles the class imbalance on the training set.
- A **RandomForestClassifier** (`class_weight="balanced"`) is trained and evaluated with
  precision/recall/ROC-AUC (accuracy alone is misleading on imbalanced data).
- Flask serves a simple web form plus a JSON API (`/api/predict`) for programmatic use.

## Project structure

```
fraud-detection/
├── app.py                     # Flask app (web UI + /api/predict + /health)
├── train_model.py             # Trains model, saves model/*.pkl
├── generate_sample_data.py    # Builds synthetic dataset (schema-matched to Kaggle's)
├── templates/index.html       # Web UI
├── model/                     # Saved model, scaler, feature names
├── data/                      # Dataset(s)
├── requirements.txt
├── Procfile                   # For Render/Heroku
└── README.md
```

## Run locally

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 1. Generate synthetic demo data (skip if you have the real Kaggle CSV)
python generate_sample_data.py

# 2. (Optional, recommended) Use the real dataset instead:
#    Download from Kaggle and place it at data/creditcard.csv
#    train_model.py automatically prefers it over the synthetic one.

# 3. Train the model
python train_model.py

# 4. Run the app
python app.py
```

Visit `http://localhost:5000`.

## API usage

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Time": 50000, "Amount": 250.5, "V1": -1.2, "V2": 0.3, ... "V28": 0.1}'
```

Response:
```json
{"prediction": "fraud", "fraud_probability": 0.87}
```

## Using the real Kaggle dataset (recommended for your internship submission)

1. Download `creditcard.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Place it at `data/creditcard.csv`.
3. Re-run `python train_model.py` — it will automatically pick up the real data,
   print classification report / confusion matrix / ROC-AUC, and overwrite `model/*.pkl`.
4. Commit the retrained model, but **do not commit the raw CSV** (it's in `.gitignore` —
   it's 150MB+ and GitHub isn't the right place for it).

## Deploy

### Option A — Render (free, easiest for a Flask app)
1. Push this repo to GitHub (see below).
2. Go to [render.com](https://render.com) → New → Web Service → connect your GitHub repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app`
5. Deploy — Render gives you a live public URL.

### Option B — Streamlit Community Cloud
If you'd rather have a Streamlit UI instead of Flask, this can be adapted; ask and I can build a
`streamlit_app.py` version too — Streamlit Cloud deploys directly from a GitHub repo for free.

## Push to GitHub

```bash
git init
git add .
git commit -m "Credit card fraud detection: RandomForest + SMOTE + Flask app"
git branch -M main
git remote add origin https://github.com/tkp278/credit-card-fraud-detection.git
git push -u origin main
```

## Notes for the internship write-up

- Imbalanced classification: **why accuracy is misleading** and precision/recall/ROC-AUC matter more.
- **SMOTE** applied only to training data (never test data) to avoid data leakage.
- Model choice: RandomForest is a strong, explainable baseline; mention that XGBoost or a
  simple neural net are natural next steps if asked to extend it.
