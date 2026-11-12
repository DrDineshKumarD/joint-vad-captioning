"""Validation operating points with a fixed empirical false-alarm budget.

The caller must supply validation predictions only. This array-based helper
cannot establish split provenance. Scores must increase with anomaly likelihood.
The returned threshold is a normal-only boundary and uses the strict ``>``
comparator, so tied normal scores never exceed the allowed false-positive count.
An empirical validation budget is not a population false-alarm guarantee.
"""
from __future__ import annotations

import math
from numbers import Real

import numpy as np
from sklearn.metrics import roc_auc_score


def _numeric_vector(values, name: str) -> np.ndarray:
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} must be a nonempty one-dimensional numeric sequence') from error
    if array.ndim != 1 or not array.size or array.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a nonempty one-dimensional numeric sequence')
    # float64 preserves supplied score distinctions and avoids threshold rounding
    # caused by doing the operating-point comparison in a lower-precision dtype.
    array = array.astype(np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError(f'{name} must contain only finite values')
    return array


def low_fpr_metrics(labels, scores, max_fpr: float = 0.1) -> dict:
    """Measure recall at a normal-only, tie-conservative validation boundary.

    ``max_fpr`` must be strictly between zero and one. With ``N`` normal
    validation videos, at most ``floor(max_fpr * N)`` may be false positives.
    Sort normal scores descending, take the score at that zero-based index,
    and predict anomaly only when ``score > threshold``. If the allowance is
    zero, this boundary is the maximum normal score. Ties may leave part of
    the budget unused. Anomalous scores never affect boundary selection.

    Both classes must be present. Inputs are converted to float64 without
    mutation; the return value contains only JSON-compatible Python scalars.
    ``standardized_partial_auc`` uses sklearn's McClish standardization, whose
    chance baseline is 0.5. It includes linear ROC interpolation and is distinct
    from the achievable discrete recall at the returned operating point.
    """
    if (isinstance(max_fpr, bool) or not isinstance(max_fpr, Real)
            or not math.isfinite(float(max_fpr)) or not 0 < float(max_fpr) < 1):
        raise ValueError('max_fpr must be a finite number strictly between zero and one')
    max_fpr = float(max_fpr)
    labels_array = _numeric_vector(labels, 'labels')
    scores_array = _numeric_vector(scores, 'scores')
    if labels_array.shape != scores_array.shape:
        raise ValueError('labels and scores must have the same length')
    if not np.isin(labels_array, (0, 1)).all():
        raise ValueError('labels must be binary values 0 and 1')
    normal = labels_array == 0
    anomalous = labels_array == 1
    normal_count, anomaly_count = int(normal.sum()), int(anomalous.sum())
    if not normal_count or not anomaly_count:
        raise ValueError('both normal and anomalous validation examples are required')
    allowed = math.floor(max_fpr * normal_count)
    boundary = float(np.sort(scores_array[normal])[::-1][allowed])
    predicted = scores_array > boundary
    false_positives = int(np.count_nonzero(predicted & normal))
    true_positives = int(np.count_nonzero(predicted & anomalous))
    if false_positives > allowed:
        raise RuntimeError('the selected boundary exceeded its false-positive budget')
    return {
        'threshold': boundary,
        'comparator': '>',
        'max_fpr': max_fpr,
        'sample_count': int(labels_array.size),
        'normal_count': normal_count,
        'anomaly_count': anomaly_count,
        'allowed_false_positives': int(allowed),
        'false_positives': false_positives,
        'true_positives': true_positives,
        'true_negatives': normal_count - false_positives,
        'false_negatives': anomaly_count - true_positives,
        'achieved_false_positive_rate': false_positives / normal_count,
        'recall': true_positives / anomaly_count,
        'standardized_partial_auc': float(roc_auc_score(
            labels_array, scores_array, max_fpr=max_fpr)),
        'video_roc_auc': float(roc_auc_score(labels_array, scores_array)),
    }
