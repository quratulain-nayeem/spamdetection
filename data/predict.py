from pathlib import Path
import argparse, numpy as np, tensorflow as tf

parser = argparse.ArgumentParser(description="SMS Spam Detector")
parser.add_argument("texts", nargs="+")
args = parser.parse_args()

HERE = Path(__file__).resolve().parent          # points to /data
model_path = HERE / "models" / "sms_spam_lstm.keras"

model = tf.keras.models.load_model(model_path)

import tensorflow as tf
texts = list(args.texts)                             # plain Python strings
arr = tf.constant(texts, dtype=tf.string)            # tf.string tensor
probs = model.predict(arr, verbose=0).ravel()
preds = (probs > 0.5).astype(int)

for txt, p, pr in zip(args.texts, preds, probs):
    print(f"{'SPAM' if p else 'HAM'} (p_spam={pr:.3f}) :: {txt}")


