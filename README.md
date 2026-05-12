# Purchase Intent Predictor
### Can AI predict whether a consumer will buy an eco-friendly product?

---

## Overview
This project builds a Random Forest classifier that predicts consumer purchase 
intent from review text. It combines TF-IDF text features with TextBlob sentiment 
scores (polarity + subjectivity) to make predictions — demonstrating how AI can 
support marketing decision-making in real time.

---

## Key Results
| Metric | Score |
|--------|-------|
| Accuracy | 88% |
| Will Buy Precision | 100% |
| Will Not Buy Recall | 100% |

---

## Live Predictor Examples
```python
predict_intent("The organic certification and fair price make this an easy yes.")
# Prediction: WILL BUY | Confidence: 66.0%

predict_intent("Too expensive and I'm not convinced by the eco claims.")
# Prediction: WILL NOT BUY | Confidence: 69.0%
```

---

## How It Works
1. TF-IDF converts review text into weighted word/phrase frequency vectors
2. TextBlob extracts polarity (-1 to +1) and subjectivity (0 to 1) scores
3. Both feature sets are combined into one input for the Random Forest model
4. Random Forest trains 100 decision trees and votes on the final prediction

---

## Why Random Forest?
Unlike Logistic Regression (used in Project 2), Random Forest:
- Handles non-linear relationships in text data better
- Is more robust to overfitting on small datasets
- Provides more reliable probability estimates

---

## Tools & Libraries
- Python 3
- scikit-learn — TF-IDF, Random Forest, model evaluation
- TextBlob — sentiment polarity and subjectivity scoring
- pandas — data handling
- matplotlib & seaborn — visualizations
- Jupyter Notebook

---

## Project Structure
purchase-intent-predictor/
│
├── purchase_intent_predictor.ipynb   # Main notebook
├── intent_charts.png                 # Confusion matrix + sentiment chart
└── README.md                         # This file

---

## Research Context
Purchase intent prediction is a core problem in AI-driven marketing. This project 
demonstrates how combining NLP features with sentiment scores improves classification 
accuracy — relevant to consumer behavior modeling, personalized marketing, and 
e-commerce recommendation systems.

---

*Built by Navya Bhatt | 2025*
