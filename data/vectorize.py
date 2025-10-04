import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf

# -------- load & split (same as before) ----------
df = pd.read_csv("data/sms_spam.csv")
X = df["message"]
y = LabelEncoder().fit_transform(df["label"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# -------- make vectorizer ----------
max_vocab = 10_000
max_len = 100

vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=max_vocab,
    output_mode="int",
    output_sequence_length=max_len
)
vectorizer.adapt(X_train.values)  # learn vocabulary from training text

# quick sanity check: turn a few texts into integer sequences
sample = tf.constant([
    "Win a FREE iPhone now!!!",
    "Are we meeting today at 5?"
])
token_ids = vectorizer(sample)
print("Vectorized shape:", token_ids.shape)       # (2, 100)
print("First row (first 20 ids):", token_ids[0][:20].numpy())
