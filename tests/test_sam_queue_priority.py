"""Priority handoff, measured memory budgets and isolated OOM retries."""
import json
from pathlib import Path
import tempfile
import unittest

from tools.sam.queue_priority import (can_start, current_attempt_oom,
    external_priority_blockers, pending_in_priority_order, required_free_mib)


class QueuePriorityTests(unittest.TestCase):
    def test_other_methods_wait_until_priority_jobs_finish(self):
        rows = [dict(task_id='a', method='fedavglora_sam', status='pending'),
                dict(task_id='b', method='fedsalora_sam', status='pending'),
                dict(task_id='c', method='fedpego_sam', status='pending')]
        methods = ['fedavglora_sam', 'fedsalora_sam']
        self.assertEqual([r['task_id'] for r in pending_in_priority_order(rows, methods)], ['a','b'])
        rows[0]['status'] = 'completed'; rows[1]['status'] = 'running'
        self.assertEqual(pending_in_priority_order(rows, methods), [])
        rows[1]['status'] = 'completed'
        self.assertEqual([r['task_id'] for r in pending_in_priority_order(rows, methods)], ['c'])

    def test_lower_queue_resumes_after_priority_completion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); status = root/'status.json'; policy = root/'priority.json'
            policy.write_text(json.dumps({'enabled': True, 'methods':['fedsalora_sam'], 'status_files':[str(status)]}))
            self.assertTrue(external_priority_blockers(policy))
            task = dict(task_id='x',method='fedsalora_sam',status='pending')
            status.write_text(json.dumps({'tasks':[task]}))
            self.assertEqual(external_priority_blockers(policy), [{'task_id':'x','status':'pending'}])
            task['status'] = 'completed'; status.write_text(json.dumps({'tasks':[task]}))
            self.assertEqual(external_priority_blockers(policy), [])

    def test_only_two_methods_use_36_gib_and_oom_fallback_requires_56(self):
        plan = {'gpu_min_free_mib':57344,'gpu_max_initial_utilization':30,
                'gpu_min_free_mib_by_method':{'fedavglora_sam':36864,'fedsalora_sam':36864}}
        available = {'free_mib':39020,'utilization_percent':0}
        for method in ('fedavglora_sam','fedsalora_sam'):
            task={'method':method}
            self.assertTrue(can_start(available,task,{},plan))
            self.assertFalse(can_start(available,task,{'retry_min_free_mib':57344},plan))
            self.assertFalse(can_start(dict(available,free_mib=36863),task,{},plan))
            self.assertFalse(can_start(dict(available,utilization_percent=90),task,{},plan))
        self.assertFalse(can_start(available,{'method':'fedpego_sam'},{},plan))

    def test_old_oom_cannot_trigger_current_attempt_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'log'
            path.write_text('CUDA out of memory\n')
            offset=path.stat().st_size
            with path.open('a') as stream: stream.write('new attempt\nValueError: invalid data\n')
            self.assertFalse(current_attempt_oom(path,offset))
            with path.open('a') as stream: stream.write('torch.OutOfMemoryError: CUDA out of memory\n')
            self.assertTrue(current_attempt_oom(path,offset))


if __name__ == '__main__':
    unittest.main()
