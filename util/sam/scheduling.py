"""SAM's fixed-budget cosine schedule, independent of Adam's parameter clocks.

Each client (and each Ditto branch) advances once per actual optimizer update.
The horizon is fixed before its first update: 200 complete local epochs.
Selection/probing, validation and communication never advance this clock.
"""
import math


MIN_LR = 1e-6
SCHEDULE_ROUNDS = 200


def schedule_contract():
    return {'name': 'cosine', 'min_lr': MIN_LR, 'max_rounds': SCHEDULE_ROUNDS,
            'clock': 'cumulative_client_branch_optimizer_steps',
            'total_steps': '200 * len(client_train_loader)',
            'warmup': False, 'restart_each_round': False,
            'short_run_or_early_stop_rescales_horizon': False}


def cosine_lr(completed_steps, total_steps, initial_lr=1e-4):
    """LR for the next update after t completed steps; t=T reaches the floor."""
    if (type(completed_steps) is not int or type(total_steps) is not int
            or total_steps < 1 or not 0 <= completed_steps <= total_steps
            or not math.isfinite(initial_lr) or initial_lr < MIN_LR):
        raise ValueError('Invalid SAM cosine schedule progress or learning rate')
    if completed_steps == total_steps:
        return MIN_LR
    return MIN_LR + (initial_lr - MIN_LR) * (1 + math.cos(math.pi * completed_steps / total_steps)) / 2


def validate_schedule_state(state, initial_lr):
    if not isinstance(state, dict) or set(state) != {
            'initial_lr', 'min_lr', 'steps_per_epoch', 'total_steps', 'completed_steps'}:
        raise ValueError('Missing or incompatible SAM cosine scheduler state')
    steps = state['steps_per_epoch']
    if (type(steps) is not int or steps < 1 or state['initial_lr'] != initial_lr
            or state['min_lr'] != MIN_LR or state['total_steps'] != SCHEDULE_ROUNDS * steps):
        raise ValueError('SAM cosine scheduler budget or learning rates changed')
    return cosine_lr(state['completed_steps'], state['total_steps'], initial_lr)


class ClientCosineSchedule:
    def __init__(self, optimizer, steps_per_epoch, initial_lr, state=None):
        self.optimizer = optimizer
        if state is None:
            state = {'initial_lr': initial_lr, 'min_lr': MIN_LR,
                     'steps_per_epoch': steps_per_epoch,
                     'total_steps': SCHEDULE_ROUNDS * steps_per_epoch, 'completed_steps': 0}
        lr = validate_schedule_state(state, initial_lr)
        if state['steps_per_epoch'] != steps_per_epoch:
            raise ValueError('SAM client loader length changed after its cosine budget was fixed')
        if state['completed_steps'] == state['total_steps']:
            raise ValueError('SAM client exhausted its 200-epoch cosine training budget')
        self.state = dict(state)
        self._set_lr(lr)

    def _set_lr(self, lr):
        for group in self.optimizer.param_groups:
            group['initial_lr'] = self.state['initial_lr']
            group['lr'] = lr

    def step(self):
        """Call immediately after a successful optimizer.step(), never before it."""
        completed = self.state['completed_steps'] + 1
        lr = cosine_lr(completed, self.state['total_steps'], self.state['initial_lr'])
        self.state['completed_steps'] = completed
        self._set_lr(lr)

    def state_dict(self):
        return dict(self.state)
