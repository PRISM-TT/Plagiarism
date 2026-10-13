"""LLM copying, BF16, GGUF conversion, scope and bounded parsing regression tests."""
import contextlib,hashlib,io,json,sqlite3,struct,tempfile,unittest
from pathlib import Path
from unittest import mock
import numpy as np
from test_checker import safetensors,archive,tar_archive,saved_image
from chroma_guard.database import Database,SCHEMA
from chroma_guard.weights import scan_weight_files
from chroma_guard.fingerprints import Fingerprint
from chroma_guard.llm import stream_fingerprint
from chroma_guard.llm_catalog import sync_llm,validate_url
from chroma_guard.cli import main

def bf16(arrays):
    h={};body=bytearray()
    for name,a in arrays.items():
        raw=(np.asarray(a,dtype='<f4').view('<u4')>>16).astype('<u2').tobytes();start=len(body);body.extend(raw)
        h[name]={'dtype':'BF16','shape':list(a.shape),'data_offsets':[start,len(body)]}
    raw=json.dumps(h,separators=(',',':')).encode();return struct.pack('<Q',len(raw))+raw+body

def gguf(arrays,kind=0,version=3):
    def s(v):r=v.encode();return struct.pack('<Q',len(r))+r
    head=b'GGUF'+struct.pack('<IQQ',version,len(arrays),0);body=bytearray();descs=[]
    for name,a in arrays.items():
        body.extend(bytes((-len(body))%32));offset=len(body);body.extend(np.asarray(a,dtype='<f4').tobytes())
        descs.append(s(name)+struct.pack('<I',a.ndim)+struct.pack('<'+'Q'*a.ndim,*a.shape[::-1])+struct.pack('<IQ',kind,offset))
    head+=b''.join(descs);head+=bytes((-len(head))%32);return head+body

class LLMTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.db=Database(self.root/'db.sqlite3',write=True)
        rng=np.random.default_rng(36181)
        self.arrays={f'layer.{i}.lora_{x}.weight':rng.normal(size=(31,64) if x=='A' else (64,31)).astype('<f4') for i in range(2) for x in ['A','B']}
        self.ref=self.write('reference.safetensors',safetensors(self.arrays));self.index(self.ref)
    def tearDown(self):self.db.close();self.tmp.cleanup()
    def write(self,name,raw):p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw);return p
    def index(self,p,source='published-llm'):
        fps,_=scan_weight_files(p);self.db.add(fps,{'id':source,'game':'llm','label':'Public adapter'});return fps[0]
    def check(self,p,game='chess'):return self.db.check(p,game,weights_only=True)
    def test_original_adapter_flags(self):self.assertIn('exact_bytes',{m['method'] for m in self.check(self.ref)['matches']})
    def test_llm_reference_also_checked_for_uno_and_bluff(self):
        for game in ['uno','bluff','chess','llm']:self.assertEqual(self.check(self.ref,game)['status'],'review_required')
    def test_independently_created_same_shape_weights_do_not_flag(self):
        rng=np.random.default_rng(90210);a={k:rng.normal(size=v.shape).astype('<f4') for k,v in self.arrays.items()}
        self.assertEqual(self.check(self.write('fresh.safetensors',safetensors(a)))['status'],'no_match_in_index')
    def test_framework_code_with_fresh_adapter_does_not_flag(self):
        self.write('fresh/agent.py',b'from peft import LoraConfig\n# same training framework\n')
        self.write('fresh/adapters/adapter_config.json',b'{"r":31,"base_model_name_or_path":"same_base"}')
        self.write('fresh/adapters/adapter_model.safetensors',safetensors({k:v+40 for k,v in self.arrays.items()}))
        r=self.check(self.root/'fresh');self.assertEqual(r['status'],'no_match_in_index');self.assertEqual(r['coverage']['inspected_artifacts'],1)
    def test_changed_code_copied_adapter_flags(self):
        self.write('team/agent.py',b'print("different implementation")')
        self.write('team/adapter_model.safetensors',self.ref.read_bytes())
        self.assertEqual(self.check(self.root/'team')['status'],'review_required')
    def test_weights_cannot_hide_behind_config_filename_in_model_folder(self):
        p=self.write('obfuscated/weights/config.json',self.ref.read_bytes())
        self.assertEqual(self.check(self.root/'obfuscated')['status'],'review_required')
    def test_config_filename_copied_weights_in_zip_and_saved_image(self):
        for name,raw in [('obfuscated.zip',archive([('weights/config.json',self.ref.read_bytes())])),('obfuscated.tar',saved_image([tar_archive([('app/weights/config.json',self.ref.read_bytes())])]))]:
            with self.subTest(name=name):self.assertEqual(self.check(self.write(name,raw))['status'],'review_required')
    def test_explicit_declared_model_overrides_metadata_filename(self):
        self.write('declared/config.json',self.ref.read_bytes());self.write('declared/submission.json',b'{"protocol":"chess.v1","models":["config.json"]}')
        self.assertEqual(self.check(self.root/'declared')['status'],'review_required')
    def test_renaming_tensor_keys_order_and_metadata_flags(self):
        p=self.write('renamed.bin',safetensors({f'renamed.{i}':a for i,a in enumerate(reversed(list(self.arrays.values())))},{'creator':'different'}))
        self.assertIn('same_tensor_values',{m['method'] for m in self.check(p)['matches']})
    def test_bf16_copy_and_reserialization(self):
        ref=self.write('bf16.safetensors',bf16(self.arrays));self.assertTrue(self.index(ref,'bf16').complete)
        changed=self.write('renamed_bf16.bin',bf16({f'new.{i}':a for i,a in enumerate(reversed(list(self.arrays.values())))}))
        self.assertIn('same_tensor_values',{m['method'] for m in self.check(changed)['matches']})
    def test_bf16_independent_weights(self):
        self.index(self.write('bf16.safetensors',bf16(self.arrays)),'bf16')
        r=self.check(self.write('new.safetensors',bf16({k:a+50 for k,a in self.arrays.items()})))
        self.assertEqual(r['status'],'no_match_in_index')
    def test_mlx_null_metadata_is_supported(self):
        raw=self.ref.read_bytes();n=struct.unpack('<Q',raw[:8])[0];h=json.loads(raw[8:8+n]);h['__metadata__']=None;head=json.dumps(h).encode()
        p=self.write('mlx.safetensors',struct.pack('<Q',len(head))+head+raw[8+n:])
        self.assertIn('same_tensor_values',{m['method'] for m in self.check(p)['matches']})
    def test_large_finite_float_samples_do_not_overflow(self):
        from chroma_guard.database import sample_similarity
        a=[{'name':'x','dtype':'<f8','shape':[128],'sample':[1e300,-1e300]*64}]
        score=sample_similarity(a,a);self.assertAlmostEqual(score['cosine'],1);self.assertEqual(score['relative_l2'],0)
    def test_floating_gguf_conversion_matches_safetensors(self):
        p=self.write('adapter.gguf',gguf(self.arrays))
        r=self.check(p);self.assertTrue(r['coverage']['tensor_inspection_complete']);self.assertIn('same_tensor_values',{m['method'] for m in r['matches']})
    def test_quantized_gguf_remains_inconclusive_without_hash_match(self):
        r=self.check(self.write('unknown.gguf',gguf(self.arrays,kind=2)))
        self.assertEqual(r['status'],'inconclusive');self.assertTrue(any('quantized GGUF' in w for w in r['warnings']))
    def test_quantized_gguf_exact_hash_still_flags(self):
        p=self.write('known.gguf',gguf(self.arrays,kind=2));self.index(p,'quantized')
        self.assertIn('exact_bytes',{m['method'] for m in self.check(p)['matches']})
    def test_small_noise_is_sampled_review_evidence(self):
        p=self.write('perturbed.safetensors',safetensors({k:a+0.00001 for k,a in self.arrays.items()}))
        self.assertIn('sampled_weight_similarity',{m['method'] for m in self.check(p)['matches']})
    def test_rank32_trimmed_to31_still_has_copy_evidence(self):
        rng=np.random.default_rng(142857)
        a={f'layer.{i}.lora_{x}.weight':rng.normal(size=(32,256) if x=='A' else (256,32)).astype('<f4') for i in range(2) for x in ['A','B']}
        self.index(self.write('rank32.safetensors',safetensors(a)),'rank32')
        trimmed={k:(v[:31,:] if 'lora_A' in k else v[:,:31]) for k,v in a.items()}
        r=self.check(self.write('rank31.safetensors',safetensors(trimmed)))
        self.assertIn('sampled_lora_rank_overlap',{m['method'] for m in r['matches']})
        self.assertNotIn('same_tensor_values',{m['method'] for m in r['matches']})
    def test_rank_independent_samples_ignore_lora_parameter_names(self):
        changed={f'renamed.{i}':a for i,a in enumerate(self.arrays.values())}
        r=self.check(self.write('renamed.safetensors',safetensors(changed)))
        self.assertIn('sampled_lora_rank_overlap',{m['method'] for m in r['matches']})
    def test_sample_only_index_reports_sample_evidence_without_file_sha(self):
        original=scan_weight_files(self.ref)[0][0]
        private=Database(self.root/'sample.sqlite3',write=True)
        try:
            sample=Fingerprint('published.safetensors','f'*64,self.ref.stat().st_size,kind='llm_sample_reference',features={'llm_prefix':original.features['llm_prefix']})
            private.add([sample],{'id':'sample','game':'llm','label':'Sampled public weights'})
            r=private.check(self.ref,'chess',weights_only=True)
            self.assertEqual(r['status'],'review_required');self.assertTrue(all(m['method']=='sampled_llm_tensor_overlap' and m['reference_sha256'] is None for m in r['matches']))
        finally:private.close()
    def test_safetensors_to_npz_matches_a_sampled_reference(self):
        original=scan_weight_files(self.ref)[0][0];private=Database(self.root/'numpy_sample.sqlite3',write=True)
        try:
            sample=Fingerprint('published.safetensors','e'*64,self.ref.stat().st_size,kind='weights',features={'llm_prefix':original.features['llm_prefix'],'llm_lora_block':original.features['llm_lora_block']})
            private.add([sample],{'id':'sample','game':'llm','label':'Sampled reference'})
            stream=io.BytesIO();np.savez(stream,**self.arrays);p=self.write('converted.npz',stream.getvalue());r=private.check(p,'chess',weights_only=True)
            self.assertEqual(r['status'],'review_required');self.assertIn('sampled_llm_tensor_overlap',{m['method'] for m in r['matches']})
        finally:private.close()
    def test_approved_frozen_base_is_exempt_and_base_only_inconclusive(self):
        sha=hashlib.sha256(self.ref.read_bytes()).hexdigest()
        with mock.patch('chroma_guard.llm.approved_bases',return_value={sha:{'label':'approved','approval_scope':'chess'}}):
            r=self.check(self.ref);self.assertEqual(r['status'],'inconclusive');self.assertFalse(r['matches']);self.assertEqual(len(r['exempt_base_weights']),1)
    def test_chess_manifest_adapter_path_outside_normal_folder(self):
        p=self.write('manifest/custom/trainable.safetensors',self.ref.read_bytes())
        self.write('manifest/submission.json',b'{"protocol":"chess.v1","adapter":"custom/trainable.safetensors"}')
        r=self.check(self.root/'manifest');self.assertEqual(r['status'],'review_required');self.assertEqual(r['sdk_contract']['game'],'triad-chess-v1')
    def test_chess_source_zip_tar_and_saved_image(self):
        files=[('submission.json',b'{"protocol":"chess.v1","adapter":"adapters/adapter_model.safetensors"}'),('adapters/adapter_model.safetensors',self.ref.read_bytes())]
        for name,raw in [('source.zip',archive(files)),('source.tar',tar_archive(files)),('image.tar',saved_image([tar_archive([('app/'+n,v) for n,v in files])]))]:
            with self.subTest(name=name):self.assertEqual(self.check(self.write(name,raw))['status'],'review_required')
    def test_invalid_header_duplicate_key_rejected(self):
        h=b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        r=self.check(self.write('duplicate.safetensors',struct.pack('<Q',len(h))+h+bytes(4)));self.assertEqual(r['status'],'inconclusive')
    def test_truncated_huge_tensor_shape_does_not_allocate(self):
        h=json.dumps({'x':{'dtype':'BF16','shape':[2**60],'data_offsets':[0,2]}}).encode()
        r=self.check(self.write('bomb.safetensors',struct.pack('<Q',len(h))+h+bytes(2)));self.assertEqual(r['status'],'inconclusive')
    def test_trailing_payload_is_not_full_tensor_inspection(self):
        r=self.check(self.write('trailing.safetensors',self.ref.read_bytes()+b'junk'));self.assertEqual(r['status'],'inconclusive')
    def test_stream_reader_rejects_truncation(self):
        with self.assertRaisesRegex(ValueError,'truncated'):stream_fingerprint(io.BytesIO(b'abc'),50,'file.safetensors')
    def test_large_direct_file_uses_llm_limit_not_legacy_512_limit(self):
        with mock.patch('chroma_guard.weights.MAX_FILE',16):self.assertEqual(self.check(self.ref)['status'],'review_required')
    def test_llm_absolute_limit_is_enforced(self):
        with mock.patch('chroma_guard.llm.MAX_LLM_FILE',16):
            with self.assertRaisesRegex(ValueError,'limit'):self.check(self.ref)
    def test_exact_reference_upgrade_preserves_aliases(self):
        p=self.write('upgrade.safetensors',safetensors({k:a+9 for k,a in self.arrays.items()}));sha=hashlib.sha256(p.read_bytes()).hexdigest()
        src={'id':'upgrade','game':'llm','label':'Metadata index'}
        self.db.add([Fingerprint('published.safetensors',sha,p.stat().st_size,kind='weights')],src)
        self.assertEqual(self.db.llm_coverage()['exact_only_artifacts'],1)
        fp=scan_weight_files(p)[0][0];self.db.add([fp],src)
        self.assertEqual(self.db.llm_coverage()['exact_only_artifacts'],0)
        self.assertEqual(len(self.db.origins(self.db.conn.execute('SELECT id FROM artifacts WHERE sha256=?',(sha,)).fetchone()[0],'chess')),2)
    def test_schema_v1_migration_keeps_source_and_origin(self):
        path=self.root/'v1.sqlite3';c=sqlite3.connect(path);c.executescript(SCHEMA.replace("'uno','bluff','chess','llm'","'uno','bluff'"));c.execute("INSERT INTO metadata VALUES('schema_version','1')");c.execute("INSERT INTO sources VALUES('legacy','uno','Legacy','','unknown','participant','{}')")
        c.execute('INSERT INTO artifacts VALUES(?,?,?,?,?,?,?,?,?)',(42,'a'*64,16,'weights',None,None,'{}','[]',0));c.execute("INSERT INTO origins VALUES(42,'legacy','weights.bin')");c.execute("INSERT INTO features VALUES('block','preserved-feature',42)");c.commit();c.close()
        old=Database(path);self.assertEqual(old.schema_version,1);old.close()
        upgraded=Database(path,write=True)
        try:
            self.assertEqual(upgraded.schema_version,2);self.assertEqual(upgraded.stats('uno')['sources'],1);self.assertEqual(upgraded.origins(42,'uno')[0]['path'],'weights.bin');self.assertEqual(upgraded.conn.execute("SELECT artifact_id FROM features WHERE hash='preserved-feature'").fetchone()[0],42);self.assertFalse(upgraded.conn.execute('PRAGMA foreign_key_check').fetchall())
        finally:upgraded.close()
    def test_cli_chess_and_llm_json_contract(self):
        for game in ['chess','llm']:
            out=io.StringIO()
            with contextlib.redirect_stdout(out):code=main([str(self.ref),'--game',game,'--db',str(self.db.path)])
            self.assertEqual(code,10);self.assertIsNone(json.loads(out.getvalue())['plagiarism_verdict'])
    def test_llm_private_unsafe_redirect_hosts_rejected(self):
        for url in ['http://huggingface.co/a','https://localhost/a','https://127.0.0.1/a','https://huggingface.co@evil.invalid/a','https://huggingface.co:444/a']:
            with self.assertRaises(ValueError):validate_url(url)
    def test_exact_only_catalog_import_never_downloads(self):
        sha=hashlib.sha256(self.ref.read_bytes()).hexdigest();rev='a'*40
        row={'id':'owner/model','repository_url':'https://huggingface.co/owner/model','revision':rev,'weight_path':'adapter_model.safetensors','download_url':'https://huggingface.co/owner/model/resolve/'+rev+'/adapter_model.safetensors','size_bytes':self.ref.stat().st_size,'host_reported_sha256':sha,'index_full_tensors':True}
        manifest=self.write('catalog.json',json.dumps({'schema_version':1,'adapters':[row]}).encode())
        with mock.patch('chroma_guard.llm_catalog.download',side_effect=AssertionError('network not permitted')):
            r=sync_llm(manifest,self.root/'index.sqlite3',self.root/'cache',exact_only=True);self.assertEqual(r['status'],'synced');self.assertEqual(r['coverage']['exact_only_artifacts'],1)
