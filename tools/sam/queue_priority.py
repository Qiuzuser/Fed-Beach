"""Admission rules shared by the submitted SAM background controllers."""
import json
from pathlib import Path


def pending_in_priority_order(rows, methods):
    """Keep other methods queued until all requested priority jobs complete."""
    methods = set(methods)
    outstanding = any(r['method'] in methods and r['status'] != 'completed' for r in rows)
    return [r for r in rows if r['status'] == 'pending'
            and (not outstanding or r['method'] in methods)]


def required_free_mib(task, row, plan):
    configured = plan.get('gpu_min_free_mib_by_method', {}).get(
        task['method'], task.get('gpu_min_free_mib', plan['gpu_min_free_mib']))
    return max(configured, row.get('retry_min_free_mib', 0))


def can_start(observation, task, row, plan):
    return (observation.get('free_mib', 0) >= required_free_mib(task, row, plan)
            and observation.get('utilization_percent', 100) <= plan['gpu_max_initial_utilization'])


def external_priority_blockers(policy_path):
    """A lower-priority queue automatically resumes when the named jobs finish."""
    if not policy_path:
        return []
    policy = json.loads(Path(policy_path).read_text())
    if not policy.get('enabled', False):
        return []
    methods = set(policy['methods'])
    blockers = []
    for path in policy['status_files']:
        try:
            state = json.loads(Path(path).read_text())
            blockers.extend({'task_id': r['task_id'], 'status': r['status']}
                            for r in state['tasks'] if r['method'] in methods and r['status'] != 'completed')
        except (OSError, ValueError, KeyError):
            blockers.append({'task_id': str(path), 'status': 'priority_status_unavailable'})
    return blockers


def current_attempt_oom(log_path, start_offset=0):
    """Inspect only this attempt; older OOMs must not relabel another failure."""
    path = Path(log_path)
    if not path.exists():
        return False
    with path.open('rb') as stream:
        stream.seek(max(start_offset, path.stat().st_size - 32768))
        text = stream.read().decode(errors='replace')
    return 'CUDA out of memory' in text or 'CUDA error: out of memory' in text
