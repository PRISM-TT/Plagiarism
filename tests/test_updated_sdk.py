"""Read-only SDK snapshot compatibility and false-positive controls."""
import json,tempfile,unittest
from pathlib import Path
import numpy as np
from test_checker import safetensors,archive,tar_archive
from chroma_guard.contracts import contract_bytes
from chroma_guard.database import Database
from chroma_guard.weights import scan_weight_files


class UpdatedSDKTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.db=Database(self.root/'db.sqlite3',write=True)
        rng=np.random.default_rng(73);self.arrays={f'layer.{i}.lora_{role}.weight':rng.normal(size=(8,64) if role=='A' else (64,8)).astype('<f4') for i in range(2) for role in ('A','B')}
        self.ref=self.write('reference.safetensors',safetensors(self.arrays));self.db.add(scan_weight_files(self.ref)[0],{'id':'published','game':'llm','label':'Reference'})
    def tearDown(self):self.db.close();self.temp.cleanup()
    def write(self,name,raw):file=self.root/name;file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(raw);return file
    def test_uno_model_objects_custom_path_folder(self):
        self.write('team/submission.json',b'{"game":"triad-uno-v1","models":[{"path":"custom/policy.bin","generated_at_build":true,"purpose":"verification"}]}')
        self.write('team/custom/policy.bin',self.ref.read_bytes())
        result=self.db.check(self.root/'team','uno',weights_only=True)
        self.assertEqual(result['status'],'review_required');self.assertEqual(result['sdk_contract']['declared_models'],['custom/policy.bin'])
    def test_uno_model_objects_zip_and_tar(self):
        manifest=b'{"game":"triad-uno-v1","models":[{"path":"custom/policy.bin"}]}'
        members=[('submission.json',manifest),('custom/policy.bin',self.ref.read_bytes())]
        for filename,raw in [('team.zip',archive(members)),('team.tar',tar_archive(members))]:
            self.assertEqual(self.db.check(self.write(filename,raw),'uno',weights_only=True)['status'],'review_required')
    def test_chess_directory_manifest_fresh_weights_no_spurious_missing_file(self):
        self.write('team/submission.json',b'{"protocol":"chess.v1","model_id":"qwen","adapter":"assets/adapter","harness_config":{}}')
        self.write('team/assets/adapter/adapter_model.safetensors',safetensors({k:a+40 for k,a in self.arrays.items()}))
        self.write('team/assets/adapter/adapter_config.json',b'{"peft_type":"LORA","r":8}')
        result=self.db.check(self.root/'team','chess',weights_only=True)
        self.assertEqual(result['status'],'no_match_in_index');self.assertFalse(result['weight_scope']['warnings'])
        self.assertEqual(result['sdk_contract']['declared_models'],['assets/adapter/adapter_model.safetensors'])
    def test_chess_directory_manifest_zip_and_tar(self):
        manifest=b'{"protocol":"chess.v1","model_id":"qwen","adapter":"assets/adapter","harness_config":{}}'
        members=[('submission.json',manifest),('assets/adapter/adapter_model.safetensors',self.ref.read_bytes())]
        for filename,raw in [('team.zip',archive(members)),('team.tar',tar_archive(members))]:
            result=self.db.check(self.write(filename,raw),'chess',weights_only=True)
            self.assertEqual(result['status'],'review_required');self.assertFalse(result['weight_scope']['warnings'])
    def test_missing_chess_weight_is_inconclusive(self):
        self.write('team/submission.json',b'{"protocol":"chess.v1","model_id":"qwen","adapter":"assets/adapter"}')
        result=self.db.check(self.root/'team','chess',weights_only=True)
        self.assertEqual(result['status'],'inconclusive');self.assertTrue(result['weight_scope']['warnings'])
    def test_unadapted_chess_capture_is_not_a_plagiarism_verdict(self):
        self.write('team/submission.json',b'{"protocol":"chess.v1","model_id":"qwen","adapter":null,"harness_config":{}}')
        result=self.db.check(self.root/'team','chess',weights_only=True)
        self.assertEqual(result['status'],'inconclusive');self.assertFalse(result['matches']);self.assertIsNone(result['plagiarism_verdict'])
    def test_object_paths_cannot_escape(self):
        self.write('team/submission.json',b'{"game":"triad-uno-v1","models":[{"path":"../outside.bin"}]}')
        with self.assertRaisesRegex(ValueError,'unsafe'):self.db.check(self.root/'team','uno',weights_only=True)
    def test_bad_model_object_or_adapter_type_rejected(self):
        for data in [{'models':[{}]},{'models':[{'path':3}]},{'protocol':'chess.v1','adapter':{}},{'protocol':'chess.v1','adapter':'../outside'}]:
            with self.subTest(data=data),self.assertRaises(ValueError):contract_bytes(json.dumps(data).encode(),'submission.json','chess')
    def test_same_architecture_50_fresh_seeds_do_not_match(self):
        for seed in range(50):
            rng=np.random.default_rng(10000+seed);arrays={k:rng.normal(size=a.shape).astype('<f4') for k,a in self.arrays.items()}
            report=self.db.check(self.write('independent.safetensors',safetensors(arrays)),'chess',weights_only=True)
            self.assertFalse(report['matches'],seed)
    def test_shared_zero_lora_b_and_fresh_a_do_not_flag_partial_overlap(self):
        first={k:(np.zeros_like(a) if '.lora_B.' in k else a) for k,a in self.arrays.items()}
        second={k:(np.zeros_like(a) if '.lora_B.' in k else a+50) for k,a in self.arrays.items()}
        self.db.add(scan_weight_files(self.write('zero-reference.safetensors',safetensors(first)))[0],{'id':'zero','game':'llm','label':'Common zero-initialized B'})
        self.assertFalse(self.db.check(self.write('zero-fresh.safetensors',safetensors(second)),'chess',weights_only=True)['matches'])


if __name__=='__main__':unittest.main()
