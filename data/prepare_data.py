import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 1. Load the dataset you saved
df = pd.read_csv("data/sms_spam.csv")
print(df.head())

# 2. Separate features and labels
X = df["message"]
y = LabelEncoder().fit_transform(df["label"])  # ham=0, spam=1

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))
