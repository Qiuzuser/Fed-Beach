"""Current VQA scoring: LLaVA-Med recall, substring accuracy, QA-weighted All."""
from collections import Counter

from util.vlm.llava_med_normalization import normalize_word


ANSWER_METRIC_PROTOCOL = 'llava_med_recall_substring_qa_weighted_v1'
METRIC_NAMES = {
    'All': 'qa_weighted_recall_accuracy',
    'Open': 'llava_med_word_recall',
    'Closed': 'normalized_substring_accuracy',
}
SELECTION_SCORE = 'QA-weighted Open Recall + Closed substring Acc, unrounded visible-client macro mean'
REFERENCE_COMMIT = 'b9a98a736d2ef05bcf5ff345be6403fb3a664eaf'


def normalize_answer(text: str) -> str:
    """Apply the original evaluation entry's lowercase + normalize_word steps."""
    return normalize_word(text.lower())


def open_recall(prediction: str, reference: str) -> float:
    """Reproduce the recall returned by upstream calculate_f1score.

    Shared words contribute their prediction-side frequency to TP; absent
    reference words contribute their reference-side frequency to FN. This
    deliberately retains the released implementation's repeated-word behavior.
    """
    predicted = Counter(normalize_answer(prediction).split())
    expected = Counter(normalize_answer(reference).split())
    if not predicted or not expected:
        return 0.0
    tp = sum(count for word, count in predicted.items() if word in expected)
    fn = sum(count for word, count in expected.items() if word not in predicted)
    return tp / (tp + fn)


def closed_accuracy(prediction: str, reference: str) -> float:
    """Reference substring hit, including non-yes/no Closed answers.

    The user-requested rule applies to every Closed answer, so the upstream
    yes/no-only gate is omitted. Empty normalized answers never score a hit.
    """
    predicted, expected = normalize_answer(prediction), normalize_answer(reference)
    return float(bool(predicted and expected) and expected in predicted)


def score_answer(prediction: str, reference: str, answer_type: str) -> float:
    kind = str(answer_type).upper()
    if kind == 'OPEN':
        # run_eval normalizes before calculate_f1score normalizes once more.
        return open_recall(normalize_answer(prediction), normalize_answer(reference))
    if kind == 'CLOSED':
        return closed_accuracy(prediction, reference)
    raise ValueError(f'Unknown answer type: {answer_type!r}')


def metric_contract():
    """Explicit scoring identity, included in every active method's fingerprint."""
    return {
        'answer_metric_protocol': ANSWER_METRIC_PROTOCOL,
        'metrics': dict(METRIC_NAMES),
        'normalization': 'LLaVA-Med v1.0.0 lower + normalize_word',
        'reference': {
            'repository': 'https://github.com/microsoft/LLaVA-Med',
            'commit': REFERENCE_COMMIT,
            'entry': 'llava/eval/run_eval.py',
            'normalizer': 'llava/eval/eval_metrics/glossary.py',
            'open_recall': 'llava/eval/eval_metrics/evaluate_metrics.py::calculate_f1score[2]',
        },
        'open': {'per_question': 'upstream TP / (TP + FN)',
                 'shared_word_frequency': 'prediction', 'missing_word_frequency': 'reference',
                 'aggregation': 'mean_over_open_QA'},
        'closed': {'per_question': 'nonempty_normalized_reference in normalized_prediction',
                   'yes_no_gate': False, 'aggregation': 'mean_over_closed_QA'},
        'empty_normalized_prediction_or_reference_score': 0.,
        'all': '(N_open * mean_open_recall + N_closed * closed_accuracy) / N_all',
        'visible_aggregation': 'compute_All_per_client_then_equal_client_mean',
        'unseen_aggregation': 'all_retained_QA_in_held_out_source',
        'overall': '(G + P + U) / 3',
        'result_value_field': 'accuracy (compatibility name; All is a composite score)',
    }
