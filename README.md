# Spam Email Classifier

Detects spam messages from their text using **Naive Bayes** and a **Linear SVM**, and saves the better model.

## Approach
- **Cleaning:** lowercase; URLs and numbers replaced with `urltoken` / `numtoken` (links and phone numbers are strong spam signals); punctuation removed.
- **Features:** TF-IDF on unigrams + bigrams.
- **Models:** Multinomial Naive Bayes and Linear SVM (class-balanced).
- **Evaluation:** stratified 80/20 split; accuracy, precision, recall, F1 and confusion matrix. Spam F1 is used to pick the best model because spam is only ~13% of the data, so accuracy alone is misleading.

## Results (SMS Spam Collection, 5,169 unique messages)
| Model | Accuracy | Spam F1 |
|---|---|---|
| Naive Bayes | 98.65% | 0.945 |
| Linear SVM | 98.84% | 0.953 |

## Setup
Requires Python 3.10+.
```bash
pip install -r requirements.txt
```

## Usage
```bash
python spam_classifier.py                       # train (auto-downloads public dataset)
python spam_classifier.py --data emails.csv     # train on your own CSV (columns: label,text)
python spam_classifier.py --predict "Free prize! Click now"
```
`label` values: `spam` / `ham`. The trained model is saved as `spam_model.joblib`.

## Dataset
Uses the public SMS Spam Collection (UCI), downloaded at runtime. For real emails, pass a CSV such as the Enron or SpamAssassin corpora in `label,text` format.

## Future work
- Add header/sender features and an email-specific dataset
- Hyperparameter tuning with `GridSearchCV`
- Streamlit or Flask web app for live filtering
