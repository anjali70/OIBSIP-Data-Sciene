# train.py (improved spam detector)
import pandas as pd
import re, string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

DATA_PATH = "spam.csv"
OUTPUT_DIR = os.path.dirname(__file__)

# Load dataset
df = pd.read_csv(DATA_PATH, encoding='latin-1')
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
if set(['v1','v2']).issubset(df.columns):
    df = df.rename(columns={'v1':'label','v2':'text'})
else:
    cols = df.columns.tolist()
    df = df.rename(columns={cols[0]:'label', cols[1]:'text'})

# Label encoding
df['label_num'] = df['label'].map(lambda x: 1 if str(x).strip().lower() in ['spam','spam\r','1','true','yes'] else 0)

# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\\S+|www\\S+|https\\S+", '', text)  # remove links
    text = re.sub(r"\\d+", '', text)                        # remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text.strip()

df['text'] = df['text'].apply(clean_text)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label_num'], stratify=df['label_num'], test_size=0.2, random_state=42
)

# Stronger vectorizer
vectorizer = TfidfVectorizer(
    strip_accents='unicode',
    stop_words='english',
    ngram_range=(1,3),  # capture 1–3 word phrases
    max_df=0.9,
    min_df=2
)

model = MultinomialNB(alpha=0.3)
pipeline = make_pipeline(vectorizer, model)

# Train
pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))

# Save model
model_path = os.path.join(OUTPUT_DIR, "spam_classifier.joblib")
joblib.dump(pipeline, model_path)
print(f"✅ Model saved to {model_path}")
