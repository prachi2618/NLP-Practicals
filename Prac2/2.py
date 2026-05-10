#FAKE NEWS DETECTION SYSTEM

import pandas as pd
import numpy as np
import re
import string
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from wordcloud import WordCloud
from gensim.models import Word2Vec

# ==========================================
# DOWNLOAD NLTK DATA
# ==========================================

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# ==========================================
# LOAD DATASET
# ==========================================

# Dataset Files:
# Fake.csv
# True.csv

fake_df = pd.read_csv("Fake.csv")
true_df = pd.read_csv("True.csv")

# Add Labels
fake_df["label"] = 0
true_df["label"] = 1

# Combine Dataset
df = pd.concat([fake_df, true_df], axis=0)

# Shuffle Dataset
df = df.sample(frac=1, random_state=42)

# TEXT CLEANING

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove HTML tags
    text = re.sub(r'<.*?>+', '', text)

    # Remove punctuation
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)

    # Remove numbers
    text = re.sub(r'\w*\d\w*', '', text)

    # Tokenization
    tokens = word_tokenize(text)

    # Remove stopwords
    tokens = [word for word in tokens if word not in stop_words]

    # Lemmatization
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(tokens)

# Apply Cleaning
df["clean_text"] = df["text"].apply(clean_text)

# WORD2VEC EMBEDDINGS

# Tokenized Sentences
tokenized_text = [text.split() for text in df["clean_text"]]

# Train Word2Vec Model
w2v_model = Word2Vec(
    sentences=tokenized_text,
    vector_size=100,
    window=5,
    min_count=2,
    workers=4
)

# Example Word Vector
print("\nWord2Vec Vector Example for word 'trump':\n")

if 'trump' in w2v_model.wv:
    print(w2v_model.wv['trump'])

# TF-IDF VECTORIZATION

tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(df["clean_text"])

y = df["label"]

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# LOGISTIC REGRESSION MODEL

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# MODEL EVALUATION

accuracy = accuracy_score(y_test, y_pred)

print("\n===================================")
print("MODEL ACCURACY")
print("===================================")

print(f"Accuracy: {accuracy:.4f}")

print("\n===================================")
print("CLASSIFICATION REPORT")
print("===================================")

print(classification_report(y_test, y_pred))

# CONFUSION MATRIX

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# ACCURACY BAR GRAPH

plt.figure(figsize=(6,5))

plt.bar(["Logistic Regression"], [accuracy])

plt.ylabel("Accuracy")
plt.title("Model Accuracy")

plt.show()

# FAKE VS REAL NEWS DISTRIBUTION

plt.figure(figsize=(6,5))

sns.countplot(x='label', data=df)

plt.xticks([0,1], ['Fake News', 'Real News'])

plt.title("Fake vs Real News Distribution")

plt.show()

# WORD CLOUD FOR FAKE NEWS

fake_words = " ".join(
    df[df['label'] == 0]["clean_text"]
)

wordcloud_fake = WordCloud(
    width=800,
    height=400,
    background_color='white'
).generate(fake_words)

plt.figure(figsize=(10,5))

plt.imshow(wordcloud_fake)

plt.axis('off')

plt.title("Fake News Word Cloud")

plt.show()

# WORD CLOUD FOR REAL NEWS

real_words = " ".join(
    df[df['label'] == 1]["clean_text"]
)

wordcloud_real = WordCloud(
    width=800,
    height=400,
    background_color='white'
).generate(real_words)

plt.figure(figsize=(10,5))

plt.imshow(wordcloud_real)

plt.axis('off')

plt.title("Real News Word Cloud")

plt.show()

# SAMPLE PREDICTION

sample_news = [

    "Government announces new education policy.",

    "Aliens have landed on Earth and taken over the city."

]

# Clean Sample Text
sample_clean = [clean_text(text) for text in sample_news]

# Convert to TF-IDF
sample_vector = tfidf.transform(sample_clean)

# Predict
predictions = model.predict(sample_vector)

print("\n===================================")
print("SAMPLE PREDICTIONS")
print("===================================\n")

for news, pred in zip(sample_news, predictions):

    label = "Real News" if pred == 1 else "Fake News"

    print("News:", news)
    print("Prediction:", label)
    print()