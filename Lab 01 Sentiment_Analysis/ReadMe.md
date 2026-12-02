# Lab 01 – Sentiment Analysis

## Objective
To explore sentiment analysis using Natural Language Processing (NLP) and implement machine learning and deep learning models to classify text as positive or negative.

## Implementation
- Explored Amazon, IMDb, and Yelp labelled sentiment datasets.
- Performed text preprocessing and cleaning.
- Analyzed word frequencies and text patterns.
- Applied Bag-of-Words feature extraction using CountVectorizer.
- Trained a Logistic Regression classification model.
- Implemented an LSTM deep learning model.
- Evaluated models using accuracy, classification reports, and confusion matrices.

## Results

| Model | Accuracy |
|---|---:|
| Logistic Regression | 80.5% |
| LSTM | 75.0% |

The Logistic Regression model achieved better test accuracy than the LSTM model in this experiment.

## Observations
- Text preprocessing and feature extraction play an important role in sentiment classification.
- Logistic Regression performed well on the prepared text features.
- The LSTM achieved high training accuracy but lower test accuracy, indicating possible overfitting.
- Model performance depends on the dataset, preprocessing methods, and training configuration.

## Learning Outcomes
- Understanding basic NLP workflows.
- Preparing text data for machine learning.
- Learning Bag-of-Words feature extraction.
- Implementing Logistic Regression and LSTM models.
- Evaluating and comparing model performance.
- Identifying overfitting through training and testing performance.

## Evidence
Screenshots of dataset exploration, preprocessing, and model results are available in:

`Screenshots/Lab_01/`

- `01_dataset_exploration.png`
- `02_text_preprocessing.png`
- `03_logistic_regression_results.png`
- `04_lstm_results.png`
