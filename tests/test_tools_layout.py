"""Classified command paths, preserved data roots and isolated source snapshots."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'docs/audits/tools_layout_20261024'


class ToolLayoutTests(unittest.TestCase):
    def test_retained_scripts_have_one_owner_and_common_contains_no_model_specific_command(self):
        record=json.loads((AUDIT/'migration.json').read_text())
        cleanup=json.loads((ROOT/'docs/audits/tools_cleanup_20261024/retired_scripts.json').read_text())
        retired={entry['path'] for entry in cleanup['scripts']}
        self.assertEqual(len(record['scripts']),31)
        self.assertTrue(retired.issubset({script['new'] for script in record['scripts']}))
        for script in record['scripts']:
            self.assertFalse((ROOT/script['old']).exists())
            self.assertEqual((ROOT/script['new']).is_file(),script['new'] not in retired)
        self.assertEqual({p.name for p in (ROOT/'tools').glob('*.py')},{'__init__.py'})
        self.assertFalse(list((ROOT/'tools').glob('*.sh')))
        self.assertEqual({p.name for p in (ROOT/'tools/common').glob('*.py')},{'__init__.py'})
        self.assertFalse(list((ROOT/'tools/common').glob('*.sh')))

    def test_local_tool_paths_do_not_depend_on_the_callers_directory(self):
        specifications={
            'tools.vlm.download_vlm_files':('ROOT',ROOT/'dataset/VLM'),
            'tools.vlm.prepare_pathvqa':('ROOT',ROOT/'dataset/VLM/PathVQA'),
            'tools.vlm.prepare_vlm_base_split':('ROOT',ROOT/'dataset/VLM'),
            'tools.vlm.prepare_vlm_source_split':('ROOT',ROOT/'dataset/VLM'),
            'tools.vlm.prepare_vlm_data':('PROJECT',ROOT),
            'tools.vlm.compare_fedsa_precision':('PROJECT',ROOT),
            'tools.vlm.run_fedsa_matched':('PROJECT',ROOT),
            'tools.sam.verify_sam_labels':('PROJECT',ROOT),
        }
        for name,(attribute,value) in specifications.items():
            with self.subTest(module=name):
                self.assertEqual(getattr(importlib.import_module(name),attribute),value)

    def test_setup_uses_project_requirements_without_installing_packages(self):
        with tempfile.TemporaryDirectory() as temporary:
            work=Path(temporary);environment=work/'environment with spaces'
            binary=environment/'bin/python';binary.parent.mkdir(parents=True)
            binary.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
            binary.chmod(0o755)
            result=subprocess.run(['bash',str(ROOT/'tools/vlm/setup_vlm_unified_env.sh')],cwd=work,
                env=dict(os.environ,VLM_UNIFIED_ENV=str(environment)),capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr)
            calls=[json.loads(line) for line in result.stdout.splitlines() if line.startswith('[')]
            self.assertEqual(calls[0],['-m','pip','install','-r',str(ROOT/'requirements-vlm-unified.txt')])
            self.assertEqual(calls[1][0],'-c')

    def test_cli_help_from_unrelated_working_directory(self):
        scripts=('clip/aggregate_results.py','clip/prepare_clip_unified_models.py','clip/prepare_isic2019_split.py',
                 'sam/prepare_nuclei_split.py','sam/verify_sam_labels.py','sam/summarize_sam.py',
                 'vlm/prepare_vlm_data.py','vlm/prepare_vlm_base_split.py','vlm/prepare_vlm_source_split.py',
                 'vlm/prepare_vlm_unified_assets.py','vlm/summarize_vlm_unified.py',
                 'vlm/compare_fedsa_precision.py','vlm/run_fedsa_matched.py')
        with tempfile.TemporaryDirectory() as directory:
            for script in scripts:
                with self.subTest(script=script):
                    result=subprocess.run([sys.executable,str(ROOT/'tools'/script),'--help'],cwd=directory,
                        env=dict(os.environ,PYTHONPATH=''),capture_output=True,text=True,timeout=45)
                    self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                    self.assertIn('usage:',result.stdout.lower())

    def test_generated_split_records_are_byte_identical(self):
        records=json.loads((AUDIT/'protected_split_hashes.json').read_text())
        self.assertTrue(records)
        for name,digest in records.items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest,name)

    def test_vlm_dispatcher_and_registry_work_from_all_four_source_snapshots(self):
        from util.vlm.registry import protocol_for
        for method in ('fedavglora_vlm','promptfl_vlm','ditto_vlm','fedspu_vlm'):
            with self.subTest(method=method),tempfile.TemporaryDirectory() as temporary:
                code=Path(temporary)
                for name in set(protocol_for(method).SOURCE_FILES):
                    target=code/name;target.parent.mkdir(parents=True,exist_ok=True)
                    target.write_bytes((ROOT/name).read_bytes())
                result=subprocess.run([sys.executable,str(code/'tools/vlm/run_vlm_benchmark.py'),
                    'llava_med','0',method,'0','--single_lr','--plan_only'],cwd=code,
                    env=dict(os.environ,PYTHONPATH='',VLM_RECIPE='unified'),capture_output=True,text=True,timeout=60)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                task,=map(json.loads,result.stdout.splitlines())
                self.assertEqual(task['method'],method)
                self.assertEqual(task['trials'][0]['command'][2],str(code/'main_vlm.py'))


if __name__=='__main__':unittest.main()
