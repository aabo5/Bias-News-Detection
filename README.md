# Bias Detection in News Articles

A machine learning project that classifies news articles about the Israel-Palestine conflict as **Biased** (opinion/editorial) or **Neutral** (factual reporting). This was built as a university course project to compare how different ML models handle text classification on real news data.

## About

The idea was to see if ML models can tell the difference between neutral news reporting and opinion-based articles. I collected articles from The Guardian using their API -- news sections count as "Neutral" and opinion columns (Comment is Free) count as "Biased". It's not a perfect split, but it works well enough as a classification task.

I trained four models and compared them:
- Logistic Regression
- Perceptron
- Linear SVM (with hyperparameter tuning)
- CNN (1D Convolutional Neural Network)

The Linear SVM ended up performing the best with ~97% accuracy and 0.995 AUC.

## Project Structure

```
bias-news-detection/
|-- data/                        # Dataset (articles collected from The Guardian)
|-- src/                         # All Python scripts
|   |-- data_loader.py           # Fetches articles from The Guardian API
|   |-- data_processing.py       # Text cleaning and preprocessing
|   |-- show_tfidf_matrix.py     # Utility to inspect TF-IDF features
|   |-- logistic_regression.py   # Logistic Regression model
|   |-- perceptron.py            # Perceptron model
|   |-- linear_svm_model.py      # Linear SVM + GridSearchCV
|   |-- cnn_text_model.py        # CNN text classifier (TensorFlow)
|-- notebooks/                   # Jupyter notebook versions of the experiments
|-- results/                     # Saved plots (confusion matrix, ROC, etc.)
|-- requirements.txt
```

## How It Works

```mermaid
flowchart LR
    A[Guardian API] --> B[Collect Articles]
    B --> C[TF-IDF / Preprocessing]
    C --> D[Train Models]
    D --> E[Evaluate]
```

1. `data_loader.py` pulls ~5000 articles from The Guardian API (2500 neutral, 2500 biased) filtered by conflict-related keywords
2. The traditional ML models (LR, Perceptron, SVM) use TF-IDF on the raw text directly
3. The CNN model uses `data_processing.py` first to clean and lemmatize the text, then learns its own word embeddings
4. All models are evaluated with accuracy, confusion matrix, ROC curve, and learning curves

## Setup

```bash
# Clone and install
git clone https://github.com/aabo5/bias-news-detection.git
cd bias-news-detection
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The dataset file (`data/guardian_text.csv`, ~43 MB) is not included in the repo. To generate it yourself:
```bash
python src/data_loader.py
```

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

The Linear SVM with TF-IDF features gave the best results:

| Metric | Value |
|--------|-------|
| Accuracy | ~97% |
| ROC AUC | 0.995 |

![Confusion Matrix](results/linear_svm_confusion_matrix.png)

![ROC Curve](results/linear_svm_roc_curve.png)

![Learning Curve](results/linear_svm_learning_curve.png)

## Technologies

Python, scikit-learn, TensorFlow/Keras, pandas, NumPy, spaCy, NLTK, matplotlib, seaborn

## Future Improvements

- Try BERT or DistilBERT instead of TF-IDF
- Add articles from other news sources (BBC, Reuters, etc.)
- Build a simple web interface with Flask or Streamlit for live predictions
- Test if the model generalizes to other controversial topics
