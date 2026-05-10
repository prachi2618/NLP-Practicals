# SMS SPAM DETECTION USING NAIVE BAYES

import pandas as pd
import re
import nltk

from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report
)

from sklearn.feature_selection import SelectKBest, chi2

from imblearn.over_sampling import RandomOverSampler

from gensim.models import Word2Vec

nltk.download('stopwords')

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("spam.csv", encoding='latin-1')

df = df[['v1', 'v2']]

df.columns = ['label', 'message']

# Convert Labels
df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

# ==========================================
# TEXT CLEANING
# ==========================================

stop_words = set(stopwords.words('english'))

def clean(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()

    words = [w for w in words if w not in stop_words]

    return " ".join(words)

df['message'] = df['message'].apply(clean)

# ==========================================
# COUNT VECTORIZER
# ==========================================

cv = CountVectorizer(max_features=3000)

X_count = cv.fit_transform(df['message'])

# ==========================================
# TF-IDF VECTORIZER
# ==========================================

tfidf = TfidfVectorizer(max_features=3000)

X = tfidf.fit_transform(df['message'])

y = df['label']

# ==========================================
# WORD EMBEDDINGS (WORD2VEC)
# ==========================================

tokens = [msg.split() for msg in df['message']]

w2v_model = Word2Vec(
    sentences=tokens,
    vector_size=100,
    window=5,
    min_count=1
)

print("\nWord Embedding Example:\n")

print(w2v_model.wv['free'])

# ==========================================
# HANDLE IMBALANCED DATASET
# ==========================================

ros = RandomOverSampler(random_state=42)

X_resampled, y_resampled = ros.fit_resample(X, y)

# ==========================================
# FEATURE SELECTION
# ==========================================

selector = SelectKBest(chi2, k=2000)

X_selected = selector.fit_transform(
    X_resampled,
    y_resampled
)

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X_selected,
    y_resampled,
    test_size=0.2,
    random_state=42
)

# ==========================================
# HYPERPARAMETER TUNING
# ==========================================

params = {
    'alpha': [0.1, 0.5, 1.0]
}

grid = GridSearchCV(
    MultinomialNB(),
    params,
    cv=3
)

grid.fit(X_train, y_train)

model = grid.best_estimator_

# ==========================================
# PREDICTION
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# PERFORMANCE ANALYSIS
# ==========================================

print("\n===================================")
print("BEST PARAMETERS")
print("===================================\n")

print(grid.best_params_)

print("\n===================================")
print("ACCURACY")
print("===================================\n")

print(accuracy_score(y_test, y_pred))

print("\n===================================")
print("CLASSIFICATION REPORT")
print("===================================\n")

print(classification_report(y_test, y_pred))

# ==========================================
# SAMPLE PREDICTIONS
# ==========================================

samples = [

    "Congratulations! You won a free lottery ticket",

    "Hey, are we meeting today?"

]

sample_clean = [clean(s) for s in samples]

sample_vec = tfidf.transform(sample_clean)

sample_vec = selector.transform(sample_vec)

pred = model.predict(sample_vec)

print("\n===================================")
print("SAMPLE PREDICTIONS")
print("===================================\n")

for s, p in zip(samples, pred):

    label = "SPAM" if p == 1 else "HAM"

    print("Message:", s)

    print("Prediction:", label)

    print()