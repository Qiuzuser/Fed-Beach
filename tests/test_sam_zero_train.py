"""A frozen native-mask baseline and seven-fold aggregation without fitting."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch

from tests.test_sam_lateft import small_segmenter
from tools.sam.evaluate_zero_train import ZeroTrainSAM, fold_results

ROOT = Path(__file__).resolve().parents[1]


class ZeroTrainTests(unittest.TestCase):
    def test_native_first_mask_no_random_task_head_or_external_prompt(self):
        native = small_segmenter().eval()
        with patch('tools.sam.evaluate_zero_train.sam_model_registry', {'vit_b':lambda checkpoint:native}):
            model = ZeroTrainSAM(None,'sam')
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        self.assertFalse(hasattr(model,'head'))
        before = {n:t.clone() for n,t in model.state_dict().items()}
        x = torch.rand(2,3,64,64)
        with torch.inference_mode():
            normalized = model.normalizer(x)
            sparse,dense = native.prompt_encoder(points=None,boxes=None,masks=None)
            masks,_ = native.mask_decoder.predict_masks(
                image_embeddings=native.image_encoder(normalized),
                image_pe=native.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse.expand(2,-1,-1),
                dense_prompt_embeddings=dense.expand(2,-1,-1,-1))
            actual = model(x)
        torch.testing.assert_close(actual,masks[:,:1],rtol=0,atol=0)
        for n,t in model.state_dict().items():
            torch.testing.assert_close(t,before[n],rtol=0,atol=0)

    def test_G_is_client_macro_P_equals_G_and_U_uses_all_heldout_splits(self):
        rows = []
        for c in range(7):
            for split in ('train','validation','test'):
                rows.extend({'client_id':c,'split':split,'dice':c/10} for _ in range(c+1))
        results = fold_results(rows,{'seed':0,'model':{}},123,2.5)
        self.assertEqual(len(results),7)
        for c,result in enumerate(results):
            self.assertEqual(result['training_steps'],0)
            self.assertEqual(result['best_round'],0)
            self.assertEqual(result['A_G'],result['A_P'])
            self.assertAlmostEqual(result['A_G'],sum(i/10 for i in range(7) if i!=c)/6)
            self.assertAlmostEqual(result['A_U'],c/10)
            self.assertEqual(result['details_at_best']['U']['n'],3*(c+1))
            self.assertIsNone(result['selection_score'])
            self.assertEqual(result['efficiency_at_stop']['trainable_params'],0)

    def test_both_unified_shells_expose_one_all_fold_baseline_job(self):
        env=dict(os.environ,SAM_PLAN_ONLY='1',SAM_PYTHON=sys.executable,SAM_FLAT_OUTPUT='1',
                 SAM_SAVE_DIR='/tmp/sam baseline result')
        for name in ('SAM_RECIPE','SAM_DATASET'):
            env.pop(name,None)
        for script,backbone in [('run_sam_benchmark.sh','sam'),('run_medsam_benchmark.sh','medsam')]:
            output=subprocess.check_output(['bash',script,'1','zero_train','all'],cwd=ROOT,env=env,text=True)
            plan=json.loads(output)
            self.assertEqual((plan['method'],plan['fold'],plan['backbone']),('zero_train_sam','all',backbone))
            self.assertIn('/tmp/sam baseline result/zero_train_sam',plan['command'])
            self.assertIn('tools/sam/evaluate_zero_train.py',plan['command'])


if __name__ == '__main__':
    unittest.main()
