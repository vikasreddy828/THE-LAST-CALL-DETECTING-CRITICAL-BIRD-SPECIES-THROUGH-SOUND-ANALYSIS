
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def compute_metrics(y_true, y_score):
    # y_true, y_score: numpy arrays (N, C)
    per_class_auroc = []
    per_class_ap = []
    C = y_true.shape[1]
    for c in range(C):
        y_c = y_true[:, c]
        y_s = y_score[:, c]
        if np.unique(y_c).size > 1:
            try:
                au = roc_auc_score(y_c, y_s)
                ap = average_precision_score(y_c, y_s)
            except Exception:
                au, ap = float('nan'), float('nan')
        else:
            au, ap = float('nan'), float('nan')
        per_class_auroc.append(au)
        per_class_ap.append(ap)
    return np.nanmean(per_class_auroc), np.nanmean(per_class_ap)
