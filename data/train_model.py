from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf

# ----- paths -----
HERE = Path(__file__).resolve().parent
csv_path = HERE / "sms_spam.csv"
models_dir = HERE / "models"
models_dir.mkdir(parents=True, exist_ok=True)
model_file = models_dir / "sms_spam_lstm.keras"   # single .keras file (Keras 3)

# ----- load & split -----
df = pd.read_csv(csv_path)
X = df["message"]
y = LabelEncoder().fit_transform(df["label"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ----- vectorizer -----
max_vocab = 10_000
max_len = 100
vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=max_vocab, output_mode="int", output_sequence_length=max_len
)
vectorizer.adapt(X_train.values)

# ----- model -----
model = tf.keras.Sequential([
    vectorizer,
    tf.keras.layers.Embedding(max_vocab, 64),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

# ----- train -----
model.fit(X_train.values, y_train, validation_split=0.2, epochs=5, batch_size=32)

# ----- evaluate -----
loss, acc = model.evaluate(X_test.values, y_test)
print(f"Test Accuracy: {acc*100:.2f}%, Loss: {loss:.4f}")

# ----- save (.keras; do NOT use save_format=) -----
model.save(model_file)
print(f"Model saved to: {model_file}")

# quick sanity predictions (optional)
texts = np.array(["Win a free iPhone now!!!", "Are we meeting today?"], dtype=str)
probs = model.predict(texts).ravel()
preds = (probs > 0.5).astype(int)
for t, p, pr in zip(texts, preds, probs):
    print(f"{'SPAM' if p else 'HAM'} (p_spam={pr:.3f}) :: {t}")

from pathlib import Path

HERE = Path(__file__).resolve().parent
(HERE / "models").mkdir(parents=True, exist_ok=True)

model_path = HERE / "models" / "sms_spam_lstm.keras"
model.save(model_path)
print(f"Model saved to: {model_path}")

