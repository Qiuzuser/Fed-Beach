"""Released FedDG-GA accuracy update on shared output Adapters and Projector.

Local and broadcast-global scores come from the same visible validation QA.
Round t uses a_t; its feedback produces a_(t+1), never a second aggregation.
"""
import math

from alg.VLM.unified_adapter import FedAvgAdapter
from util.common.generalization_adjustment import adjust_ga_weights, ga_step
from util.vlm.protocol import cpu_copy


class FedDGGAAdapter(FedAvgAdapter):
    needs_aggregation_feedback = True
    state_version = 'vlm_adapter_ga_released_accuracy_v1'

    def __init__(self, args, model, train_counts):
        if args.alg != 'feddgga_vlm':
            raise ValueError('FedDGGAAdapter requires feddgga_vlm')
        super().__init__(args, model, train_counts)
        self.ga_weights = {c: 1. / len(self.counts) for c in self.counts}
        self.ga_history = []
        self.before_scores = {}
        self.pending_client = None
        self.awaiting_global_feedback = False

    def aggregation_weight(self, client, name):
        # Exactly the same dynamic weight for every Adapter/Projector tensor.
        return self.ga_weights[client]

    def train_client(self, client, loader, round_idx):
        if self.pending_client is not None or self.awaiting_global_feedback:
            raise ValueError('Complete GA validation feedback before further local training')
        result = super().train_client(client, loader, round_idx)
        self.pending_client = client
        return result

    def local_model(self, client):
        if client != self.pending_client or client not in self.seen:
            raise ValueError('GA must evaluate the just-trained client before its weights are replaced')
        return self.model

    @staticmethod
    def _score(metrics):
        all_scores = metrics['All']
        score, count = all_scores['accuracy'], all_scores['count']
        if not isinstance(count, int) or count < 1 or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('GA requires a nonempty validation set and VQA All score in [0,1]')
        return float(score), count

    def observe_client_validation(self, client, metrics, seconds):
        self.local_model(client)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid GA validation duration')
        score, count = self._score(metrics)
        self.before_scores[client] = {'accuracy': score, 'QA': count, 'seconds': seconds}
        self.observe_memory()
        self.pending_client = None

    def aggregate(self):
        if (self.pending_client is not None or self.awaiting_global_feedback
                or set(self.before_scores) != set(self.counts)):
            raise ValueError('GA requires local validation for every visible client before aggregation')
        super().aggregate()
        self.awaiting_global_feedback = True

    def adjust_aggregation_weights(self, round_idx, global_validation):
        if not self.awaiting_global_feedback or round_idx != self.completed_rounds - 1:
            raise ValueError('GA adjustment must follow aggregation and broadcast exactly once')
        if set(global_validation) != set(self.counts):
            raise ValueError('GA global validation must cover exactly the visible clients')
        after = {}
        for client, metrics in global_validation.items():
            score, count = self._score(metrics)
            if count != self.before_scores[client]['QA']:
                raise ValueError('Local/global GA feedback must use the same validation QA')
            after[client] = score
        before = {c: v['accuracy'] for c, v in self.before_scores.items()}
        step = ga_step(self.args.ga_step_size, round_idx, self.args.rounds)
        weights = adjust_ga_weights(self.ga_weights, before, after, step)
        self.ga_history.append({
            'round': self.completed_rounds, 'weights_used': dict(self.ga_weights),
            'local_validation': cpu_copy(self.before_scores), 'global_validation': after,
            'accuracy_gap': {c: after[c] - before[c] for c in self.counts},
            'step_size': step, 'weights_next': dict(weights),
        })
        self.ga_weights = weights
        # Two FP64 score scalars/client; counts are known split metadata.
        self.communication['ga_feedback_upload'] = self.completed_rounds * len(self.counts) * 16
        self.before_scores.clear()
        self.awaiting_global_feedback = False

    def efficiency(self):
        result = super().efficiency()
        result['ga_feedback'] = {
            'metric': 'visible validation QA-weighted Open Recall + Closed Acc',
            'additional_local_validation_QA': {
                c: sum(r['local_validation'][c]['QA'] for r in self.ga_history) for c in self.counts},
            'additional_local_validation_seconds': {
                c: sum(r['local_validation'][c]['seconds'] for r in self.ga_history) for c in self.counts},
            'global_validation_reused': True,
            'score_upload_bytes': self.completed_rounds * len(self.counts) * 16,
            'weights_next': dict(self.ga_weights),
            'last_adjustment': cpu_copy(self.ga_history[-1]) if self.ga_history else None,
        }
        return result

    def state_dict(self):
        if self.pending_client is not None or self.before_scores or self.awaiting_global_feedback:
            raise ValueError('GA checkpoint requires completed local/global validation and weight adjustment')
        state = super().state_dict()
        state['ga'] = {'version': self.state_version, 'weights': dict(self.ga_weights),
                       'history': cpu_copy(self.ga_history)}
        return state

    def load_state_dict(self, state):
        ga = state.get('ga', {})
        if ga.get('version') != self.state_version or len(ga.get('history', [])) != state['completed_rounds']:
            raise ValueError('Missing or incomplete GA checkpoint state')
        expected = {c: 1. / len(self.counts) for c in self.counts}
        try:
            for round_idx, record in enumerate(ga['history']):
                if record['round'] != round_idx + 1 or record['weights_used'] != expected:
                    raise ValueError('Invalid GA round or aggregation weight history')
                before = record['local_validation']; after = record['global_validation']
                if set(before) != set(self.counts) or set(after) != set(self.counts):
                    raise ValueError('GA checkpoint has different feedback clients')
                for c, value in before.items():
                    self._score({'All': {'accuracy': value['accuracy'], 'count': value['QA']}})
                    self._score({'All': {'accuracy': after[c], 'count': value['QA']}})
                    if not math.isfinite(value['seconds']) or value['seconds'] < 0:
                        raise ValueError('Invalid GA feedback duration')
                step = ga_step(self.args.ga_step_size, round_idx, self.args.rounds)
                pre = {c: before[c]['accuracy'] for c in self.counts}
                expected = adjust_ga_weights(expected, pre, after, step)
                if (record['step_size'] != step or record['weights_next'] != expected
                        or record['accuracy_gap'] != {c: after[c] - pre[c] for c in self.counts}):
                    raise ValueError('Inconsistent GA adjustment history')
            if ga['weights'] != expected:
                raise ValueError('GA next-round weights do not match saved feedback')
            if state['communication'].get('ga_feedback_upload', 0) != state['completed_rounds'] * len(self.counts) * 16:
                raise ValueError('Incomplete GA communication accounting')
        except (KeyError, TypeError) as exc:
            raise ValueError('Malformed GA checkpoint') from exc
        super().load_state_dict(state)
        self.ga_weights = dict(ga['weights'])
        self.ga_history = cpu_copy(ga['history'])
        self.before_scores.clear()
        self.pending_client = None
        self.awaiting_global_feedback = False
