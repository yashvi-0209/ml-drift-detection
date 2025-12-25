from sklearn.metrics import f1_score

def evaluate(model, X, y):
    return f1_score(y, model.predict(X))