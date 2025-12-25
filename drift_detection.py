from scipy.stats import ks_2samp
from config import *

def detect_data_drift(reference_batch, current_batch):
    drifted = 0
    for i in range(reference_batch.shape[1]):
        _, p = ks_2samp(reference_batch[:, i], current_batch[:, i])
        if p < KS_PVALUE_THRESHOLD:
            drifted += 1
    return drifted > (reference_batch.shape[1] // 2)

def detect_concept_drift(baseline_f1, current_f1):
    return (baseline_f1 - current_f1) > PERFORMANCE_DROP_THRESHOLD