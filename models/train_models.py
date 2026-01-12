

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def train_and_save_model(file, target_col, model_name):
    file_path = os.path.join(BASE_DIR, file)
    print(f"\n📂 Reading file: {file_path}")

    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return

    data = pd.read_csv(file_path)

    # ✅ Clean & check
    data = data.dropna()
    X = data.drop(columns=[target_col])
    y = data[target_col].astype(int)

    # ✅ Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_scaled, y)

    models_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    joblib.dump((scaler, model), os.path.join(models_dir, f"{model_name}.pkl"))
    print(f"✅ {model_name} model trained and saved successfully!")

if __name__ == "__main__":
    train_and_save_model("datasets/covid_dataset.csv", "COVID_Positive", "covid_model")
    print("✅✅ COVID model trained successfully!")
