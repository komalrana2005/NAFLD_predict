# AI-Based Detection and Prediction of NAFLD

Detection and prediction of **Non-Alcoholic Fatty Liver Disease (NAFLD)** using clinical tabular data and liver ultrasound imaging.

## Dataset

| Data | Location | Size |
|------|----------|------|
| Clinical records | `~/Downloads/nafld_dataset.csv` | 2,000 rows, 15 features |
| NAFLD ultrasound images | `~/Downloads/BEHSOF/NAFLD/` | 1,517 images |
| Non-NAFLD ultrasound images | `~/Downloads/BEHSOF/Non-NAFLD/` | 152 images |

### Clinical Features
Age, Gender, BMI, Weight, Height, Glucose, Cholesterol, Triglycerides, ALT, AST, Bilirubin, Albumin, Blood Pressure, Diabetes History

## Project Structure

```
nafld/
├── frontend/             # Streamlit user interface
│   └── app.py
├── backend/              # Auth, inference, reporting and shared services
├── model/                # Model definitions and saved artifacts
│   └── artifacts/        # Trained .joblib and .pt files
├── training/             # Clinical and image training entry points
├── dataset/              # Data loaders and sample ultrasound images
├── results/              # Generated evaluation plots and reports
├── config.yaml           # Dataset paths and hyperparameters
└── requirements.txt
```

The full clinical and ultrasound datasets stay at the paths specified in
`config.yaml`. Update that file if you move them into `dataset/`.

## Setup

```bash
cd nafld
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**macOS (XGBoost):** If you see a `libomp` error, run:
```bash
brew install libomp
```

Update `config.yaml` if your dataset paths differ.

## Training

```bash
# Clinical model (~1-2 min, compares 8 models)
python -m training.train_clinical

# Swin Transformer image model (~15-30 min on CPU)
python -m training.train_image
```

## Prediction

```bash
# Clinical sample
python -m backend.predict --clinical

# Ultrasound image
python -m backend.predict --image /path/to/ultrasound.jpg
```

## Web App

```bash
streamlit run frontend/app.py
```

## Explainability and diet guidance

- Clinical predictions include SHAP feature contributions. Ultrasound results do not include SHAP explanations.
- Every valid result includes a conservative diet plan. To generate that plan with MedGemma instead of the built-in fallback, run an OpenAI-compatible MedGemma server and set the following environment variables before starting Streamlit:

## AI Integration (Groq)

The application uses the Groq API for AI-powered explanations.

Configure your API key using Streamlit secrets:

```toml
GROQ_API_KEY = "your_groq_api_key"

## Models

| Model | Algorithm | Input | Selection |
|-------|-----------|-------|-----------|
| Clinical | Logistic Regression, Random Forest, XGBoost, Gradient Boosting, SVM, KNN, Decision Tree, Naive Bayes | 15 clinical features | Best accuracy auto-selected |
| Image | RESNET-18 | Ultrasound JPG |

## Disclaimer

This project is for **research and educational purposes only**. It is not a medical device and should not be used for clinical diagnosis.
