"""Video-level detection metrics without GPU or third-party dependencies.

Scores must increase with anomaly likelihood. Average precision uses the
stepwise precision/recall definition, including whole groups of tied scores;
it is not a trapezoidal area under the precision/recall curve.
"""
from __future__ import annotations

import math
from numbers import Real


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite real number')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f'{name} must be a finite real number')
    return result


def _validated_rows(rows: list[dict]) -> tuple[list[dict], list[str]]:
    if not isinstance(rows, list) or not rows:
        raise ValueError('rows must be a nonempty list of video records')
    identifiers = set()
    cleaned = []
    score_fields = ['anomaly_score']
    for field in ('visual_only_score', 'reconstruction_score'):
        present = [field in row for row in rows if isinstance(row, dict)]
        if any(present):
            if len(present) != len(rows) or not all(present):
                raise ValueError(f'{field} must be present on every row or no rows')
            score_fields.append(field)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f'row {index} must be a dictionary')
        identifier = row.get('sample_id')
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError(f'row {index} needs a nonempty string sample_id')
        if identifier in identifiers:
            raise ValueError(f'duplicate sample_id: {identifier}')
        identifiers.add(identifier)
        label = row.get('binary_label')
        if isinstance(label, bool) or not isinstance(label, Real) or label not in (0, 1):
            raise ValueError(f'{identifier}: binary_label must be 0 or 1')
        record = {'sample_id': identifier, 'binary_label': int(label)}
        for field in score_fields:
            record[field] = _finite_number(row.get(field), f'{identifier}: {field}')
        cleaned.append(record)
    return cleaned, score_fields


def _score_groups(rows: list[dict], score_field: str, *, reverse: bool = False):
    """Yield (score, positive count, negative count), handling ties together."""
    ordered = sorted(rows, key=lambda row: row[score_field], reverse=reverse)
    index = 0
    while index < len(ordered):
        score = ordered[index][score_field]
        positives = negatives = 0
        while index < len(ordered) and ordered[index][score_field] == score:
            if ordered[index]['binary_label']:
                positives += 1
            else:
                negatives += 1
            index += 1
        yield score, positives, negatives


def _rank_metrics(rows: list[dict], score_field: str) -> tuple[float | None, float]:
    positives = sum(row['binary_label'] for row in rows)
    negatives = len(rows) - positives
    auc = None
    if positives and negatives:
        # Count positive-negative orderings; a tie contributes half a win.
        negative_below = 0
        twice_wins = 0
        for _, group_positive, group_negative in _score_groups(rows, score_field):
            twice_wins += group_positive * (2 * negative_below + group_negative)
            negative_below += group_negative
        auc = twice_wins / (2 * positives * negatives)
    average_precision = 0.0
    if positives:
        true_positive = false_positive = 0
        for _, group_positive, group_negative in _score_groups(rows, score_field, reverse=True):
            true_positive += group_positive
            false_positive += group_negative
            average_precision += (group_positive / positives) * (
                true_positive / (true_positive + false_positive))
    return auc, average_precision


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def detection_metrics(rows: list[dict], threshold: float | None = None,
                      comparator: str = '>=') -> dict:
    """Evaluate one score per video with a threshold fixed outside this call.

    Pass a threshold selected using validation data only. This function never
    selects or tunes one. The default comparator ``>=`` predicts a score equal
    to the threshold as anomalous. Use ``>`` with a strict normal-score boundary
    selected by the low-FPR validation protocol; ties then remain negative.
    Optional score fields must cover every row. AUC is None with a missing
    class; all zero-denominator rates are exactly 0.0 and documented in
    limitations. Balanced accuracy is (recall + specificity) / 2.
    """
    if not isinstance(comparator, str) or comparator not in ('>=', '>'):
        raise ValueError("comparator must be '>=' or '>'")
    cleaned, score_fields = _validated_rows(rows)
    positives = sum(row['binary_label'] for row in cleaned)
    negatives = len(cleaned) - positives
    result = {
        'n': len(cleaned), 'normal_count': negatives, 'anomaly_count': positives,
        'limitations': [],
    }
    if not positives or not negatives:
        result['limitations'].append(
            'Only one class is present: ROC AUC is undefined. Missing-class '
            'rates use 0.0; balanced accuracy averages recall and specificity '
            'with that convention and cannot establish two-class performance.')
    if not positives:
        result['limitations'].append(
            'No anomalous videos are present: average precision is reported '
            'as 0.0 and does not measure anomaly retrieval.')
    names = {
        'anomaly_score': ('video_roc_auc', 'average_precision'),
        'visual_only_score': ('visual_only_roc_auc', 'visual_only_average_precision'),
        'reconstruction_score': ('reconstruction_roc_auc', 'reconstruction_average_precision'),
    }
    for field in score_fields:
        auc, average_precision = _rank_metrics(cleaned, field)
        auc_name, ap_name = names[field]
        result[auc_name] = auc
        result[ap_name] = average_precision
    if threshold is not None:
        threshold = _finite_number(threshold, 'threshold')
        tp = fp = tn = fn = 0
        for row in cleaned:
            predicted_positive = (row['anomaly_score'] > threshold if comparator == '>'
                                  else row['anomaly_score'] >= threshold)
            if row['binary_label']:
                if predicted_positive:
                    tp += 1
                else:
                    fn += 1
            elif predicted_positive:
                fp += 1
            else:
                tn += 1
        precision = _ratio(tp, tp + fp)
        recall = _ratio(tp, tp + fn)
        specificity = _ratio(tn, tn + fp)
        result.update({
            'threshold': threshold, 'threshold_comparator': comparator,
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'accuracy': _ratio(tp + tn, len(cleaned)),
            'balanced_accuracy': (recall + specificity) / 2,
            'precision': precision, 'recall': recall, 'specificity': specificity,
            'f1': _ratio(2 * tp, 2 * tp + fp + fn),
            'false_positive_rate': _ratio(fp, fp + tn),
        })
    return result


def select_validation_threshold(rows: list[dict], rule: str = 'youden_j') -> dict:
    """Select a threshold using labeled validation records only.

    Every record must explicitly have split='val'; test records are rejected.
    The caller remains responsible for truthful split provenance. Candidates
    are finite observed anomaly scores, excluding the infinity/above-maximum
    sentinel sometimes used to represent an all-negative ROC operating point.
    Predictions use score >= threshold, as in detection_metrics. Ties in
    Youden's J select the highest threshold to prefer fewer false positives.
    """
    if rule != 'youden_j':
        raise ValueError("selection rule must be 'youden_j'")
    cleaned, _ = _validated_rows(rows)
    if any(row.get('split') != 'val' for row in rows):
        raise ValueError("threshold selection requires split='val' on every row")
    positives = sum(row['binary_label'] for row in cleaned)
    negatives = len(cleaned) - positives
    if not positives or not negatives:
        raise ValueError('validation threshold selection requires both normal and anomalous videos')
    tp = fp = 0
    best_numerator = None
    best_threshold = None
    # Descending iteration and strict improvement retain the highest threshold
    # on ties. Compare integer numerators to avoid floating-point tie drift.
    for threshold, group_positive, group_negative in _score_groups(
            cleaned, 'anomaly_score', reverse=True):
        tp += group_positive
        fp += group_negative
        numerator = tp * negatives - fp * positives
        if best_numerator is None or numerator > best_numerator:
            best_numerator = numerator
            best_threshold = threshold
    return {
        'threshold': best_threshold,
        'selection_rule': rule,
        'validation_sample_count': len(cleaned),
        'validation_metric_value': best_numerator / (positives * negatives),
    }
