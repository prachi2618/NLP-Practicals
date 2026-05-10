# TWITTER SENTIMENT ANALYSIS USING LSTM

import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

nltk.download('stopwords')

# ==========================================
# LOAD DATASET
# ==========================================

cols = ['target','id','date','flag','user','text']

df = pd.read_csv(
    "training.1600000.processed.noemoticon.csv",
    encoding='latin-1',
    names=cols
)

df = df[['target','text']].sample(30000)

# Convert labels
df['target'] = df['target'].replace(4,1)

# ==========================================
# TEXT CLEANING
# ==========================================

stop_words = set(stopwords.words('english'))

def clean(text):

    text = text.lower()

    text = re.sub(r'http\S+|@\w+|#','', text)

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()

    words = [w for w in words if w not in stop_words]

    return " ".join(words)

df['text'] = df['text'].apply(clean)

# ==========================================
# TOKENIZATION & PADDING
# ==========================================

tokenizer = Tokenizer(num_words=5000)

tokenizer.fit_on_texts(df['text'])

seq = tokenizer.texts_to_sequences(df['text'])

X = pad_sequences(seq, maxlen=100)

y = df['target']

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================================
# LSTM MODEL
# ==========================================

model = Sequential([
    Embedding(5000, 128, input_length=100),
    LSTM(64),
    Dense(1, activation='sigmoid')
])

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# ==========================================
# TRAIN MODEL
# ==========================================

history = model.fit(
    X_train,
    y_train,
    epochs=3,
    batch_size=128,
    validation_split=0.2
)

# ==========================================
# ACCURACY GRAPH
# ==========================================

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title("Accuracy")
plt.legend(['Train','Validation'])

plt.show()

# ==========================================
# LOSS GRAPH
# ==========================================

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.title("Loss")
plt.legend(['Train','Validation'])

plt.show()

# ==========================================
# ROC CURVE
# ==========================================

y_pred = model.predict(X_test)

fpr, tpr, _ = roc_curve(y_test, y_pred)

roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label='AUC = %0.2f' % roc_auc)

plt.plot([0,1],[0,1],'--')

plt.xlabel("FPR")
plt.ylabel("TPR")

plt.title("ROC Curve")

plt.legend()

plt.show()