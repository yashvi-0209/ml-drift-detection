import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from joblib import dump
from config import *

def train():
    data = pd.read_csv(DATA_PATH)
    train_data = data[data["time"] < TRAIN_SPLIT_TIME]

    X_train = train_data.drop(columns=["target", "time"])
    y_train = train_data["target"]

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    preds = model.predict(X_train)
    f1 = f1_score(y_train, preds)

    dump(model, MODEL_PATH)
    print(f"[INFO] Baseline model trained | F1: {f1:.3f}")

if __name__ == "__main__":
    train()