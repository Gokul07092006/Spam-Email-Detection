# 📧 Spam Email Detection using Machine Learning

## Project Overview

This project detects whether an email is **Spam** or **Not Spam** using Machine Learning.

The system uses **TF-IDF** for text feature extraction and **Multinomial Naive Bayes** for classification.

A Streamlit web application is provided to allow users to enter email content and receive a prediction.

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* NLTK
* Matplotlib
* Seaborn
* Joblib
* Streamlit

## Machine Learning Workflow

```text
Email Dataset
     ↓
Data Cleaning
     ↓
Text Preprocessing
     ↓
TF-IDF Feature Extraction
     ↓
Train/Test Split
     ↓
Multinomial Naive Bayes
     ↓
Model Evaluation
     ↓
Spam / Not Spam Prediction
     ↓
Streamlit Web Application
```

## Dataset

The project uses a Kaggle spam email dataset containing email text and spam labels.

The dataset contains:

* 5,728 original email records
* `text` — email content
* `spam` — target label

After removing duplicate records, 5,695 emails were used for model development.

## Model Performance

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 98.51% |
| Precision | 98.49% |
| Recall    | 95.26% |
| F1-Score  | 96.85% |

## Confusion Matrix

```text
                 Predicted
              Not Spam   Spam

Actual
Not Spam         861       4
Spam              13     261
```

## Project Structure

```text
MINOR PROJECT/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│
├── models/
│   ├── spam_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── screenshots/
│
└── src/
    ├── load_dataset.py
    ├── preprocess.py
    ├── train_model.py
    └── predict.py
```

## How to Run

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project

```bash
cd "MINOR PROJECT"
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
python -m streamlit run app.py
```

## Author

**Gokul**

Minor Project — Spam Email Detection using Machine Learning
