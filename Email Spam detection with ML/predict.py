# predict.py - classify text as spam or not
import sys, joblib, os

model_path = os.path.join(os.path.dirname(__file__), 'spam_classifier.joblib')

if not os.path.exists(model_path):
    print("Model not found. Train first using: python train.py")
    sys.exit(1)

model = joblib.load(model_path)

if len(sys.argv) < 2:
    print("Usage: python predict.py \"your message here\"")
    sys.exit(1)

text = " ".join(sys.argv[1:])
pred = model.predict([text])[0]
print("SPAM" if pred == 1 else "HAM (not spam)")
