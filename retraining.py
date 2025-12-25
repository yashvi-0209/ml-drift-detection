from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from joblib import dump
from config import *

def retrain(X, y):
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    f1 = f1_score(y, model.predict(X))
    dump(model, MODEL_PATH)
    return f1
