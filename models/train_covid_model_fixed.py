import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

print("🚀 Starting retraining for Covid model...")

# ✅ Load correct dataset
df = pd.read_csv("datasets/datasets/covid.csv")

# ✅ Correct columns
X = df[["Fever", "Cough", "Fatigue", "LossTasteSmell", "DifficultyBreathing"]]
y = df["COVID_Positive"]

# Split, scale, train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

acc = model.score(X_test_scaled, y_test)
print(f"✅ Model retrained successfully with accuracy: {acc:.2f}")

# ✅ Overwrite old model (no need to delete manually)
joblib.dump((scaler, model), "models/covid_model.pkl")

print("💾 Updated covid_model.pkl successfully!")
