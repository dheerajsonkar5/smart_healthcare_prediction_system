import pandas as pd
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("datasets/liver.csv")
X = df.drop("Dataset", axis=1)
y = df["Dataset"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression(max_iter=1000)
model.fit(X_scaled, y)

with open("models/liver_model.pkl","wb") as f:
    pickle.dump((scaler, model), f)

print("Liver model saved!")
