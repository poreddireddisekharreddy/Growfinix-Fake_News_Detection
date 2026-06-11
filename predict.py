import joblib
from preprocess import clean_text

model = joblib.load("model/news_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

def predict_news(text):

    text = clean_text(text)

    vector = vectorizer.transform([text])

    prediction = model.predict(vector)[0]

    confidence = max(
        model.predict_proba(vector)[0]
    ) * 100

    if prediction == 1:
        return "REAL NEWS", confidence

    return "FAKE NEWS", confidence