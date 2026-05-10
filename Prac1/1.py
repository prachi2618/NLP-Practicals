import pandas as pd
import time
import nltk
import re
from collections import Counter
from nltk.tokenize import wordpunct_tokenize
from nltk.tokenize import TreebankWordTokenizer
from nltk.tokenize import TweetTokenizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

nltk.download('punkt')

# Load Dataset
df = pd.read_csv("IMDB Dataset.csv")

# Use smaller sample for faster testing
df = df.sample(10000, random_state=42)

reviews = df['review']
labels = df['sentiment']

# Convert labels
labels = labels.map({'positive':1, 'negative':0})

# -------------------------------
# Tokenizers
# -------------------------------

treebank = TreebankWordTokenizer()
tweet_tok = TweetTokenizer()

def whitespace_tokenizer(text):
    return text.split()

def punctuation_tokenizer(text):
    return wordpunct_tokenize(text)

def treebank_tokenizer(text):
    return treebank.tokenize(text)

def tweet_tokenizer(text):
    return tweet_tok.tokenize(text)

tokenizers = {
    "Whitespace": whitespace_tokenizer,
    "Punctuation": punctuation_tokenizer,
    "Treebank": treebank_tokenizer,
    "Tweet": tweet_tokenizer
}

results = []

# -------------------------------
# Comparative Analysis
# -------------------------------

for name, tokenizer in tokenizers.items():

    print(f"\nRunning {name} Tokenizer...")

    start = time.time()

    # Tokenize
    tokenized_reviews = reviews.apply(tokenizer)

    end = time.time()

    processing_time = end - start

    # Vocabulary
    vocab = set()

    for tokens in tokenized_reviews:
        vocab.update(tokens)

    vocab_size = len(vocab)

    # Convert tokens back to text
    processed_text = tokenized_reviews.apply(lambda x: " ".join(x))

    # Feature Extraction
    vectorizer = CountVectorizer(max_features=5000)

    X = vectorizer.fit_transform(processed_text)

    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42
    )

    # Train Classifier
    model = MultinomialNB()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    # Word Frequency
    all_words = []

    for tokens in tokenized_reviews:
        all_words.extend(tokens)

    word_freq = Counter(all_words).most_common(10)

    results.append({
        "Tokenizer": name,
        "Vocabulary Size": vocab_size,
        "Accuracy": accuracy,
        "Processing Time": processing_time,
        "Top Words": word_freq
    })

# -------------------------------
# Results Table
# -------------------------------

results_df = pd.DataFrame(results)

print("\nComparative Results:\n")
print(results_df)

# -------------------------------
# Visualization
# -------------------------------

plt.figure(figsize=(10,5))
plt.bar(results_df['Tokenizer'], results_df['Vocabulary Size'])
plt.title("Vocabulary Size Comparison")
plt.ylabel("Vocabulary Size")
plt.show()

plt.figure(figsize=(10,5))
plt.bar(results_df['Tokenizer'], results_df['Accuracy'])
plt.title("Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()

plt.figure(figsize=(10,5))
plt.bar(results_df['Tokenizer'], results_df['Processing Time'])
plt.title("Processing Time Comparison")
plt.ylabel("Time (seconds)")
plt.show()