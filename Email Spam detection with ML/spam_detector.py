# spam_detector.py - importable functions for your code
import os, joblib

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'spam_classifier.joblib')

def load_model(path=None):
    p = MODEL_PATH if path is None else path
    return joblib.load(p)

def predict_text(text, model=None):
    if model is None:
        model = load_model()
    pred = model.predict([text])[0]
    return 'spam' if pred == 1 else 'ham'
