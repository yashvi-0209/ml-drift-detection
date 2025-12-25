import numpy as np
import pandas as pd
from config import *

np.random.seed(RANDOM_SEED)

def generate_data():
    X = np.random.normal(0, 1, size=(N_SAMPLES, N_FEATURES))
    weights = np.array([1.2, -1.5, 0.8, 0.0, 0.5])
    logits = X @ weights
    y = (logits > 0).astype(int)

    drift_start = int(N_SAMPLES * 0.6)
    X[drift_start:] += np.random.normal(1.5, 0.5, size=X[drift_start:].shape)

    data = pd.DataFrame(X, columns=[f"f{i}" for i in range(N_FEATURES)])
    data["target"] = y
    data["time"] = np.arange(N_SAMPLES)

    data.to_csv(DATA_PATH, index=False)
    print("[INFO] Synthetic dataset generated with drift.")

if __name__ == "__main__":
    generate_data()