# ==========================================
# TOPIC MODELLING & DOCUMENT CLUSTERING
# USING K-MEANS
# ==========================================

# pip install pandas nltk scikit-learn matplotlib seaborn gensim

import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.cluster import KMeans

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora.dictionary import Dictionary

nltk.download('stopwords')

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_json("News_Category_Dataset_v3.json", lines=True)

df = df[['headline']].dropna().sample(5000)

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

df['text'] = df['headline'].apply(clean)

# ==========================================
# TF-IDF VECTORIZATION
# ==========================================

vectorizer = TfidfVectorizer(max_features=3000)

X = vectorizer.fit_transform(df['text'])

# ==========================================
# K-MEANS CLUSTERING
# ==========================================

k = 5

kmeans = KMeans(
    n_clusters=k,
    random_state=42
)

clusters = kmeans.fit_predict(X)

df['cluster'] = clusters

# ==========================================
# TOPIC DISTRIBUTION
# ==========================================

terms = vectorizer.get_feature_names_out()

print("\n===================================")
print("TOP WORDS PER CLUSTER")
print("===================================\n")

for i in range(k):

    center_words = kmeans.cluster_centers_[i]

    top_idx = center_words.argsort()[-10:]

    print(f"\nCluster {i+1} Topics:\n")

    for idx in reversed(top_idx):

        print(terms[idx])

# ==========================================
# COHERENCE SCORE
# ==========================================

texts = [t.split() for t in df['text']]

dictionary = Dictionary(texts)

topics = []

for i in range(k):

    center_words = kmeans.cluster_centers_[i]

    top_idx = center_words.argsort()[-10:]

    topic_words = [terms[idx] for idx in top_idx]

    topics.append(topic_words)

coherence_model = CoherenceModel(
    topics=topics,
    texts=texts,
    dictionary=dictionary,
    coherence='c_v'
)

coherence_score = coherence_model.get_coherence()

print("\n===================================")
print("COHERENCE SCORE")
print("===================================\n")

print(round(coherence_score, 3))

# ==========================================
# PCA VISUALIZATION
# ==========================================

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X.toarray())

plt.figure(figsize=(8,6))

sns.scatterplot(
    x=X_pca[:,0],
    y=X_pca[:,1],
    hue=clusters,
    palette='tab10'
)

plt.title("K-Means Clusters using PCA")

plt.show()

# ==========================================
# t-SNE VISUALIZATION
# ==========================================

tsne = TSNE(
    n_components=2,
    random_state=42
)

X_tsne = tsne.fit_transform(X.toarray()[:1000])

plt.figure(figsize=(8,6))

sns.scatterplot(
    x=X_tsne[:,0],
    y=X_tsne[:,1],
    hue=clusters[:1000],
    palette='tab10'
)

plt.title("K-Means Clusters using t-SNE")

plt.show()