# Fake News Detection using NLP & Machine Learning

An educational NLP text-classification project that predicts whether a news headline or article text resembles the **Fake** or **Real** examples learned from its training dataset. It uses TF-IDF features and compares three machine-learning classifiers, with an interactive Streamlit application for testing text.

> **Important disclaimer:** This is an educational text classifier, not a fact-checking system. A prediction does not verify a claim, establish its truth, or replace checking reliable sources.

## Application Screenshots

### 1. Application interface
![Fake News Detection application interface](Screenshots/app-interface.png.png)

### 2. Example input
![Example headline entered into the application](Screenshots/input-example.png.png)

### 3. Model prediction
![Example prediction result](Screenshots/prediction-result.png.png)

### 4. Verification checklist
![Application verification checklist](Screenshots/verification-checklist.png.png)

## Features

- Text preprocessing and TF-IDF vectorization.
- Comparison of Logistic Regression, Multinomial Naive Bayes, and Linear SVM.
- Evaluation using accuracy, precision, recall, F1-score, classification reports, and confusion matrices.
- Best-model selection using weighted F1-score.
- Saved Scikit-learn pipeline for reuse in the Streamlit app.
- Interactive Streamlit interface for classifying a headline or article text.
- Linear SVM decision-margin display; it is explicitly not represented as a probability.
- Separate text-pattern signals and a verification checklist. These do not change the model prediction or prove whether a claim is true.

## Dataset

The training script expects a CSV file named `News_dataset.csv` in the project root, with at least these columns:

| Column | Description |
|---|---|
| `title` | News headline |
| `label` | Target label |

The project uses the label convention `0 = Fake` and `1 = Real`. The local WELFake CSV used for the demonstrated training run also contains `text` and `Unnamed: 0` columns; the training script selects the title and label fields.

**The dataset is not included in this repository.** Obtain it from its original source and comply with its license and terms. Place the file in the repository root before training. Do not commit the large dataset to this repository.

## Model Evaluation

The following results are from the local training run shared for this project, using a held-out test set of 12,437 records.

| Model | Accuracy | Weighted F1-score |
|---|---:|---:|
| Logistic Regression | 90.71% | 90.70% |
| Multinomial Naive Bayes | 88.27% | 88.23% |
| **Linear SVM (selected)** | **91.20%** | **91.19%** |

### Selected Linear SVM classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 0 (Fake) | 0.92 | 0.93 | 0.92 | 6,882 |
| 1 (Real) | 0.91 | 0.90 | 0.90 | 5,555 |
| **Weighted average** | **0.91** | **0.91** | **0.91** | **12,437** |

Confusion matrix (rows = actual labels, columns = predicted labels):

```text
                 Predicted
                 Fake  Real
Actual Fake      6369   513
Actual Real       582  4973
```

These are results from the shown run and may vary if the dataset, split, preprocessing, or environment changes. They are not a guarantee of real-world accuracy.

## Repository Contents

- `app.py` — Streamlit application.
- `train_model.py` — training, comparison, evaluation, and model-saving script.
- `fake_news_pipeline.joblib` — saved trained pipeline used by the app.
- `requirements.txt` — Python dependencies.
- `Fake News Classification.ipynb` — Jupyter notebook.
- `Screenshots/` — application screenshots.
- `News_dataset.csv` — local training input; not committed to this repository.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/jeetpatilprofessional-blip/Fake-News-Detection-NLP-ML.git
cd Fake-News-Detection-NLP-ML
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add the dataset

Place your licensed `News_dataset.csv` file in the project root. It must contain `title` and `label` columns using the label mapping described above.

### 5. Train the model (optional if using the committed model)

```bash
python train_model.py
```

The script compares the three classifiers and saves the selected pipeline as `fake_news_pipeline.joblib`.

### 6. Run the Streamlit app

```bash
streamlit run app.py
```

The application loads the saved `fake_news_pipeline.joblib` file. If you retrain the model, the generated pipeline replaces the previous local model.

## Interpreting the Application

- **Prediction:** The classifier's learned text-pattern label (Fake or Real).
- **Decision margin:** A Linear SVM decision score, not a probability or calibrated confidence value.
- **Text-pattern signals:** Simple rule-based indicators displayed separately from the ML prediction.
- **Verification checklist:** Practical reminders to check original sources, dates, and independent reporting.

## Limitations

- The model learns patterns in its training data; it does not determine factual truth.
- Headlines or short excerpts may omit important context.
- False positives and false negatives are possible.
- Rule-based text signals are simple heuristics and may flag legitimate text or miss misleading content.
- The application does not query live news sources or independently verify claims.
- Only load Joblib/pickle model files from trusted sources.

## Tech Stack

Python, Pandas, scikit-learn, TF-IDF, Logistic Regression, Multinomial Naive Bayes, Linear SVM, Streamlit, and Joblib.

## Author

**Jeet Patil** — [GitHub Profile](https://github.com/jeetpatilprofessional-blip)
