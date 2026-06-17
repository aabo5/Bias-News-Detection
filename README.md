# 📰 Bias Detection in News Articles

> **University Course Project** — Comparing ML models for detecting editorial bias in news coverage of the Israel-Palestine conflict.

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-CNN-red?logo=tensorflow&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

## About

This project explores whether machine learning models can distinguish between **neutral news reporting** and **opinion-based (biased) articles**. I collected ~5,000 articles from The Guardian using their API — news sections are labeled as "Neutral" and opinion columns (*Comment is Free*) are labeled as "Biased." It's not a perfect split, but it works well as a binary text classification task.

Four models were trained and compared:

| Model | Description |
|-------|-------------|
| **Logistic Regression** | Baseline linear classifier |
| **Perceptron** | Single-layer linear model |
| **Linear SVM** | Support Vector Machine with GridSearchCV hyperparameter tuning |
| **CNN** | 1D Convolutional Neural Network with learned word embeddings |

**Best result:** The Linear SVM achieved **~97% accuracy** and **0.995 AUC**, outperforming all other models on this dataset.

## Project Structure

```
bias-news-detection/
├── data/                        # Dataset (articles collected from The Guardian)
├── src/                         # All Python scripts
│   ├── data_loader.py           # Fetches articles from The Guardian API
│   ├── data_processing.py       # Text cleaning and preprocessing
│   ├── show_tfidf_matrix.py     # Utility to inspect TF-IDF features
│   ├── logistic_regression.py   # Logistic Regression model
│   ├── perceptron.py            # Perceptron model
│   ├── linear_svm_model.py      # Linear SVM + GridSearchCV
│   └── cnn_text_model.py        # CNN text classifier (TensorFlow)
├── notebooks/                   # Jupyter notebook versions of the experiments
├── results/                     # Saved plots (confusion matrices, ROC curves, etc.)
├── requirements.txt
└── README.md
```

## How It Works

```mermaid
flowchart LR
    A[Guardian API] --> B[Collect Articles]
    B --> C[TF-IDF / Preprocessing]
    C --> D[Train Models]
    D --> E[Evaluate]
```

1. **Data Collection** — `data_loader.py` pulls ~5,000 articles from The Guardian API (2,500 neutral, 2,500 biased) filtered by conflict-related keywords
2. **Feature Extraction** — The traditional ML models (LR, Perceptron, SVM) use TF-IDF on the raw text directly
3. **Deep Learning Pipeline** — The CNN model uses `data_processing.py` first to clean and lemmatize the text, then learns its own word embeddings
4. **Evaluation** — All models are evaluated with accuracy, confusion matrix, ROC curve, and learning curves

## Setup

```bash
# Clone and install
git clone https://github.com/aabo5/bias-news-detection.git
cd bias-news-detection
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

> [!NOTE]
> The dataset file (`data/guardian_text.csv`, ~43 MB) is not included in the repo due to size. To generate it yourself, run `python src/data_loader.py` (requires a Guardian API key).

## Usage

```bash
# Run any of the traditional ML models
python src/logistic_regression.py
python src/perceptron.py
python src/linear_svm_model.py

# For the CNN, preprocess first then train
python src/data_processing.py
python src/cnn_text_model.py
```

## Results

### Linear SVM (Best Model)

The Linear SVM with TF-IDF features and GridSearchCV tuning gave the best overall performance:

| Metric   | Value |
|----------|-------|
| Accuracy | ~97%  |
| ROC AUC  | 0.995 |

<p align="center">
  <img src="results/SVMConMatrix.jpeg" alt="SVM Confusion Matrix" width="400"/>
  <img src="results/SVM_roc_curve.png" alt="SVM ROC Curve" width="400"/>
</p>
<p align="center">
  <img src="results/SVM_learning_curve.png" alt="SVM Learning Curve" width="500"/>
</p>

---

### Logistic Regression

<p align="center">
  <img src="results/LogisticRegressionConMatrix.png" alt="Logistic Regression Confusion Matrix" width="400"/>
  <img src="results/LogisticRegressionROC.png" alt="Logistic Regression ROC Curve" width="400"/>
</p>
<p align="center">
  <img src="results/LogisticRegressionLearningCurve.png" alt="Logistic Regression Learning Curve" width="500"/>
</p>

---

### Perceptron

<p align="center">
  <img src="results/PreceptronConMatrix.png" alt="Perceptron Confusion Matrix" width="400"/>
  <img src="results/PreceptronROC.png" alt="Perceptron ROC Curve" width="400"/>
</p>
<p align="center">
  <img src="results/PreceptronLearningCurve.png" alt="Perceptron Learning Curve" width="500"/>
</p>

---

### CNN (1D Convolutional Neural Network)

<p align="center">
  <img src="results/CNN_ConfusionMatrix.png" alt="CNN Confusion Matrix" width="400"/>
  <img src="results/CNN_ROC.png" alt="CNN ROC Curve" width="400"/>
</p>
<p align="center">
  <img src="results/CNN_LearningCurve.png" alt="CNN Learning Curve" width="500"/>
</p>

## Technologies Used

- **Language:** Python 3.8+
- **ML / Deep Learning:** scikit-learn, TensorFlow / Keras
- **NLP:** spaCy, NLTK, TF-IDF
- **Data:** pandas, NumPy
- **Visualization:** matplotlib, seaborn

## Acknowledgments

- Articles sourced from [The Guardian Open Platform](https://open-platform.theguardian.com/)
- Built as part of a university machine learning course
