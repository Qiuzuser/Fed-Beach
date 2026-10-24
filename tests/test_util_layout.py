"""Module ownership, unchanged seeds and relocatable experiment code snapshots."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'docs/audits/util_layout_20261024'


class UtilityLayoutTests(unittest.TestCase):
    def test_retained_modules_have_one_owner_and_no_flat_wrappers(self):
        records=json.loads((AUDIT/'migration.json').read_text())['modules']
        cleanup=json.loads((ROOT/'docs/audits/util_cleanup_20261024/removed_modules.json').read_text())
        retired={entry['path'] for entry in cleanup['modules']}
        self.assertEqual(len(records),36)
        self.assertTrue(retired.issubset({record['new'] for record in records}))
        self.assertEqual({p.name for p in (ROOT/'util').glob('*.py')},{'__init__.py'})
        self.assertEqual({p.name for p in (ROOT/'util').iterdir() if p.is_dir() and p.name!='__pycache__'},
                         {'clip','sam','vlm','common'})
        for record in records:
            self.assertFalse((ROOT/record['old']).exists())
            self.assertEqual((ROOT/record['new']).is_file(),record['new'] not in retired)
        for name in ('clip','sam','vlm','common'):
            self.assertTrue((ROOT/'util'/name/'__init__.py').is_file())

    def test_seed_algorithms_match_the_pre_migration_streams(self):
        from util.common.randomness import json_seed_for,repr_seed_for
        from util.clip.protocol import seed_for as clip_seed
        from util.vlm.protocol import seed_for as vlm_seed
        from datautil.vlm.prepare_data_vlm import seed_for as legacy_data_seed
        for filename,function in [('before_json_seeds.json',json_seed_for),('before_repr_seeds.json',repr_seed_for)]:
            values=json.loads((AUDIT/filename).read_text())
            self.assertEqual([function(*p) for p in values['cases']],values['outputs'])
        self.assertIs(clip_seed,json_seed_for)
        self.assertIs(legacy_data_seed,json_seed_for)
        self.assertIs(vlm_seed,repr_seed_for)

    def test_common_helpers_do_not_import_model_specific_modules(self):
        script="""
import sys
from util.common import benchmark_protocol,randomness,layer_selection,generalization_adjustment,prompt_schedule
assert not any(name.startswith(('util.clip.', 'util.sam.', 'util.vlm.')) for name in sys.modules)
best,ref,bad,improved=benchmark_protocol.update_selection(.5005,.5,.5,0,.001)
assert (best,ref,bad,improved)==(.5005,.5,1,True)
"""
        result=subprocess.run([sys.executable,'-c',script],cwd=ROOT,capture_output=True,text=True,timeout=60)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_root_paths_and_all_vlm_protocols_resolve_after_migration(self):
        from util.clip.protocol import ROOT as clip_root,SOURCE_FILES as clip_files
        from util.vlm.protocol import ROOT as vlm_root
        from util.vlm.registry import METHODS,protocol_for
        self.assertEqual(clip_root,ROOT);self.assertEqual(vlm_root,ROOT)
        files=set(clip_files)
        for method in METHODS:files.update(protocol_for(method).SOURCE_FILES)
        for name in files:self.assertTrue((ROOT/name).is_file(),name)

    def test_vlm_snapshots_import_from_the_snapshot_root_without_the_live_checkout(self):
        from util.vlm.registry import protocol_for
        for method in ('fedavglora_vlm','promptfl_vlm','ditto_vlm','fedspu_vlm'):
            with self.subTest(method=method),tempfile.TemporaryDirectory() as temporary:
                code=Path(temporary)
                for name in set(protocol_for(method).SOURCE_FILES):
                    destination=code/name;destination.parent.mkdir(parents=True,exist_ok=True)
                    destination.write_bytes((ROOT/name).read_bytes())
                script="""
from pathlib import Path
import sys
from main_vlm import parse_args
from util.vlm.protocol import ROOT
from util.vlm.registry import protocol_for
assert ROOT==Path.cwd()
args=parse_args(['--alg',sys.argv[1]])
assert args.model_path.is_relative_to(ROOT)
assert all((ROOT/name).is_file() for name in protocol_for(args.alg).SOURCE_FILES)
assert args.micro_batch*args.accumulation==128
"""
                result=subprocess.run([sys.executable,'-c',script,method],cwd=code,
                    env=dict(os.environ,PYTHONPATH=''),capture_output=True,text=True,timeout=60)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__':unittest.main()
