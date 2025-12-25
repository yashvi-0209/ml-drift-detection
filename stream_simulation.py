import pandas as pd
from joblib import load
from config import *
from drift_detection import detect_data_drift, detect_concept_drift
from retraining import retrain
from utils import evaluate

def simulate():
    data = pd.read_csv(DATA_PATH)
    model = load(MODEL_PATH)

    ref = data[data["time"] < TRAIN_SPLIT_TIME]
    X_ref = ref.drop(columns=["target", "time"]).values
    y_ref = ref["target"].values

    baseline_f1 = evaluate(model, X_ref, y_ref)
    print(f"[BASELINE] F1: {baseline_f1:.3f}")

    for start in range(TRAIN_SPLIT_TIME, len(data), BATCH_SIZE):
        batch = data.iloc[start:start + BATCH_SIZE]
        X = batch.drop(columns=["target", "time"]).values
        y = batch["target"].values

        f1 = evaluate(model, X, y)

        if detect_data_drift(X_ref, X) or detect_concept_drift(baseline_f1, f1):
            print(f"[ALERT] Drift detected at batch {start}")
            baseline_f1 = retrain(X, y)
            model = load(MODEL_PATH)
            print(f"[RETRAINED] New F1: {baseline_f1:.3f}")
        else:
            print(f"[OK] Batch {start} | F1: {f1:.3f}")

if __name__ == "__main__":
    simulate()