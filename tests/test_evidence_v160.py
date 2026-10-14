import contextlib,hashlib,io,json,tempfile,unittest
from pathlib import Path
from unittest import mock
import numpy as np
from test_checker import safetensors,archive,tar_archive,saved_image
from chroma_guard.database import Database
from chroma_guard.weights import scan_weight_files
from chroma_guard.cli import main
from chroma_guard.online import sync_hf,public_json
from chroma_guard.advanced import summarize


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.db=Database(self.root/'refs.sqlite3',write=True)
        rng=np.random.default_rng(315)
        self.arrays={f'layer.{i}.lora_{role}.weight':rng.normal(size=(8,64) if role=='A' else (64,8)).astype('<f4') for i in range(2) for role in ('A','B')}
        self.ref=self.write('reference.safetensors',safetensors(self.arrays));self.index(self.ref)
    def tearDown(self):self.db.close();self.tmp.cleanup()
    def write(self,name,data):p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);return p
    def index(self,path,identity='ref'):
        fps,_=scan_weight_files(path);self.db.add(fps,{'id':identity,'game':'llm','label':'Generated reference'});return fps
    def check(self,path):return self.db.check(path,'chess',weights_only=True)
    def methods(self,path):return {m['method'] for m in self.check(path)['matches']}
    def cli(self,args):
        out=io.StringIO()
        with contextlib.redirect_stdout(out):code=main(list(map(str,args)))
        return code,json.loads(out.getvalue())
    def test_factor_scaling_is_sampled_product_evidence(self):
        a={k:v*(2 if '.lora_A.' in k else .5) for k,v in self.arrays.items()};path=self.write('scaled.safetensors',safetensors(a))
        report=self.check(path);self.assertIn('sampled_lora_product_similarity',{m['method'] for m in report['matches']})
        for m in report['matches']:self.assertFalse(m['cheating_established']);self.assertIsNone(m['human_decision'])
    def test_paired_permutation_is_sampled_product_evidence(self):
        a={k:(v[::-1,:] if '.lora_A.' in k else v[:,::-1]) for k,v in self.arrays.items()}
        self.assertIn('sampled_lora_product_similarity',self.methods(self.write('permuted.safetensors',safetensors(a))))
    def test_invertible_factor_rotation_is_detected(self):
        matrix=np.eye(8,dtype='<f4');matrix[0,1]=.25;inverse=np.linalg.inv(matrix)
        a={k:(matrix@v if '.lora_A.' in k else v@inverse) for k,v in self.arrays.items()}
        self.assertIn('sampled_lora_product_similarity',self.methods(self.write('rotated.safetensors',safetensors(a))))
    def test_small_ranks_one_and_four_are_supported(self):
        for rank in (1,4):
            a={k:(v[:rank,:] if '.lora_A.' in k else v[:,:rank]) for k,v in self.arrays.items()}
            self.index(self.write(f'rank{rank}.safetensors',safetensors(a)),f'rank-{rank}')
            scaled={k:v*(2 if '.lora_A.' in k else .5) for k,v in a.items()}
            self.assertIn('sampled_lora_product_similarity',self.methods(self.write(f'scaled{rank}.safetensors',safetensors(scaled))))
    def test_float64_export_matches_numeric_values(self):
        stream=io.BytesIO();np.savez(stream,**{k:v.astype('<f8') for k,v in self.arrays.items()})
        self.assertIn('same_numeric_values',self.methods(self.write('cast.npz',stream.getvalue())))
    def test_flattening_matches_numeric_sequence(self):
        self.assertIn('same_flat_numeric_values',self.methods(self.write('flat.safetensors',safetensors({k:v.reshape(-1) for k,v in self.arrays.items()}))))
    def test_transposition_matches_orientation_identity(self):
        self.assertIn('same_matrix_values_up_to_transpose',self.methods(self.write('transpose.safetensors',safetensors({k:v.T for k,v in self.arrays.items()}))))
    def test_constant_and_zero_summaries_are_uninformative(self):
        self.assertFalse(summarize('a.lora_B.weight',np.zeros((64,8),dtype='<f4')))
        self.assertFalse(summarize('a',np.ones(256,dtype='<f4')))
    def test_oversized_advanced_tensor_skipped(self):
        with mock.patch('chroma_guard.advanced.MAX_TENSOR',1):self.assertFalse(summarize('a',np.arange(256,dtype='<f4')))
    def test_independent_models_are_not_product_matches(self):
        for seed in range(20):
            rng=np.random.default_rng(91000+seed);a={k:rng.normal(size=v.shape).astype('<f4') for k,v in self.arrays.items()}
            self.assertFalse(self.check(self.write('independent.safetensors',safetensors(a)))['matches'])
    def test_independent_deterministic_training_match_stays_neutral(self):
        def train(seed):
            rng=np.random.default_rng(seed);x=rng.normal(size=(96,32)).astype('<f4');teacher=rng.normal(size=(32,8)).astype('<f4');y=x@teacher
            w=rng.normal(size=(32,8)).astype('<f4');initial=float(np.mean((x@w-y)**2))
            for _ in range(80):w-=np.float32(.02)*(x.T@(x@w-y))/len(x)
            self.assertLess(float(np.mean((x@w-y)**2)),initial);return w
        first=train(42);second=train(42);self.assertTrue(np.array_equal(first,second))
        self.index(self.write('trained-a.safetensors',safetensors({'trained.weight':first})),'trained-a')
        code,report=self.cli([self.write('trained-b.safetensors',safetensors({'trained.weight':second})),'--game','uno','--db',self.db.path])
        self.assertEqual(code,10);self.assertIsNone(report['plagiarism_verdict']);self.assertFalse(report['review_policy']['automatic_penalty']);self.assertFalse(report['review_policy']['cheating_established'])
        self.assertTrue(any('Independent deterministic' in explanation for m in report['matches'] for explanation in m['alternative_explanations']))
    def test_different_training_seeds_do_not_match(self):
        for seed in (77,78):
            rng=np.random.default_rng(seed);x=rng.normal(size=(96,32)).astype('<f4');y=rng.normal(size=(96,8)).astype('<f4');w=np.zeros((32,8),dtype='<f4')
            for _ in range(40):w-=np.float32(.02)*(x.T@(x@w-y))/len(x)
            if seed==77:self.index(self.write('trained.safetensors',safetensors({'trained.weight':w})),'trained')
            else:self.assertFalse(self.check(self.write('fresh-trained.safetensors',safetensors({'trained.weight':w})))['matches'])
    def test_against_local_model_and_packet_export(self):
        transformed={k:v*(2 if '.lora_A.' in k else .5) for k,v in self.arrays.items()};path=self.write('other.safetensors',safetensors(transformed));out=self.root/'results/evidence.json'
        before=hashlib.sha256(self.db.path.read_bytes()).hexdigest()
        code,report=self.cli([path,'--game','chess','--db',self.db.path,'--against',self.ref,'--report',out])
        self.assertEqual(code,10);self.assertEqual(report,json.loads(out.read_text()));self.assertTrue(report['additional_comparisons']);self.assertTrue(report['artifact_inventory']);self.assertTrue(report['evidence_packet']['reference_indexes'])
        self.assertEqual(before,hashlib.sha256(self.db.path.read_bytes()).hexdigest())
    def test_against_private_database(self):
        code,report=self.cli([self.ref,'--game','chess','--db',self.db.path,'--against-db',self.db.path])
        self.assertEqual(code,10);self.assertEqual(report['additional_comparisons'][0]['label'],'additional-index-1')
    def test_report_cannot_overwrite_submission_or_database(self):
        for target in (self.ref,self.db.path):
            before=hashlib.sha256(target.read_bytes()).hexdigest();code,report=self.cli([self.ref,'--game','chess','--db',self.db.path,'--report',target]);self.assertEqual(code,2)
            self.assertEqual(before,hashlib.sha256(target.read_bytes()).hexdigest())
    def test_regular_checks_never_call_online(self):
        with mock.patch('chroma_guard.online.sync_hf',side_effect=AssertionError('network not authorized')):
            self.assertEqual(self.cli([self.ref,'--game','chess','--db',self.db.path])[0],10)
    def metadata(self):
        raw=self.ref.read_bytes();return {'sha':'a'*40,'siblings':[{'rfilename':'adapter_model.safetensors','size':len(raw),'lfs':{'sha256':hashlib.sha256(raw).hexdigest(),'size':len(raw)}}]}
    def test_online_hash_index_needs_no_model_download(self):
        with mock.patch('chroma_guard.online.public_json',return_value=self.metadata()) as request,mock.patch('chroma_guard.online.download') as download:
            result=sync_hf(self.root/'online.sqlite3',self.root/'cache',[],['test/model'],1)
            self.assertEqual(result['weight_file_origins_indexed'],1);download.assert_not_called();self.assertFalse(result['participant_uploads']);self.assertNotIn(hashlib.sha256(self.ref.read_bytes()).hexdigest(),request.call_args.args[0])
    def test_online_metadata_lookup_merges_neutral_evidence(self):
        online=self.root/'online.sqlite3'
        with mock.patch('chroma_guard.online.public_json',return_value=self.metadata()):
            code,report=self.cli([self.ref,'--game','chess','--db',self.db.path,'--online','--hf-repo','test/model','--online-max-repos','1','--online-db',online])
        self.assertEqual(code,10);self.assertFalse(report['online_lookup']['participant_uploads']);self.assertTrue(report['additional_comparisons'])
    def test_online_failure_remains_incomplete(self):
        independent=self.write('fresh.safetensors',safetensors({k:v+60 for k,v in self.arrays.items()}))
        with mock.patch('chroma_guard.online.public_json',side_effect=OSError('offline')):
            code,report=self.cli([independent,'--game','chess','--db',self.db.path,'--online','--hf-repo','test/model','--online-max-repos','1','--online-db',self.root/'online.sqlite3'])
        self.assertEqual(code,20);self.assertTrue(report['online_lookup']['failures']);self.assertFalse(report['review_policy']['automatic_penalty'])
    def test_online_refuses_overwriting_primary_index(self):
        self.assertEqual(self.cli([self.ref,'--game','chess','--db',self.db.path,'--online','--online-db',self.db.path])[0],2)
    def test_online_private_hosts_and_invalid_repository_rejected(self):
        with self.assertRaises(ValueError):public_json('http://127.0.0.1/data')
        with mock.patch('chroma_guard.online.public_json') as request:
            with self.assertRaises(ValueError):sync_hf(self.root/'online.sqlite3',self.root/'cache',[],['../secret'],1)
            request.assert_not_called()
    def test_product_evidence_survives_saved_image_and_npz(self):
        scaled={k:v*(2 if '.lora_A.' in k else .5) for k,v in self.arrays.items()};raw=safetensors(scaled)
        image=self.write('team.tar',saved_image([tar_archive([('app/adapter_model.safetensors',raw)])]))
        self.assertIn('sampled_lora_product_similarity',self.methods(image))
        stream=io.BytesIO();np.savez(stream,**scaled);self.assertIn('sampled_lora_product_similarity',self.methods(self.write('converted.npz',stream.getvalue())))
    def test_wrong_manifest_value_types_fail_closed(self):
        self.write('team/submission.json',b'{"game":{},"models":[]}')
        self.assertEqual(self.cli([self.root/'team','--game','uno','--db',self.db.path])[0],2)
    def test_larger_reference_ranks_are_comparison_only(self):
        rng=np.random.default_rng(183)
        for rank in (64,128):
            a={'module.lora_A.weight':rng.normal(size=(rank,64)).astype('<f4'),'module.lora_B.weight':rng.normal(size=(64,rank)).astype('<f4')}
            self.index(self.write(f'large{rank}.safetensors',safetensors(a)),f'large-{rank}')
            scaled={k:v*(2 if '.lora_A.' in k else .5) for k,v in a.items()}
            self.assertIn('sampled_lora_product_similarity',self.methods(self.write(f'large-scaled{rank}.safetensors',safetensors(scaled))))
    def test_nonfinite_numeric_values_do_not_make_similarity_features(self):
        values=np.arange(256,dtype='<f4');values[0]=np.nan
        self.assertFalse(summarize('bad',values))
    def test_non_lora_labels_do_not_create_product_evidence(self):
        fp=scan_weight_files(self.write('ordinary.safetensors',safetensors({'matrix':np.arange(256,dtype='<f4').reshape(16,16)})))[0][0]
        self.assertFalse(fp.advanced)
    def test_online_corrupt_metadata_is_partial(self):
        data=self.metadata();data['siblings'][0]['lfs']=['invalid']
        with mock.patch('chroma_guard.online.public_json',return_value=data):result=sync_hf(self.root/'online.sqlite3',self.root/'cache',[],['test/model'],1)
        self.assertEqual(result['status'],'partial');self.assertTrue(result['failures'])
    def test_online_pinned_identity_and_path_are_validated(self):
        for data in [{'sha':'main','siblings':[]},{'sha':'a'*40,'siblings':[{'rfilename':'../bad.safetensors','lfs':{},'size':1}]}]:
            with mock.patch('chroma_guard.online.public_json',return_value=data):result=sync_hf(self.root/'online.sqlite3',self.root/'cache',[],['test/model'],1)
            self.assertEqual(result['status'],'partial')
    def test_online_full_acquisition_records_independent_verification(self):
        with mock.patch('chroma_guard.online.public_json',return_value=self.metadata()),mock.patch('chroma_guard.online.download',return_value=self.ref):
            result=sync_hf(self.root/'full.sqlite3',self.root/'cache',[],['test/model'],1,full_budget_mb=1)
        self.assertEqual(result['full_payloads_acquired'],1)
        db=Database(self.root/'full.sqlite3')
        try:self.assertTrue(json.loads(db.conn.execute('SELECT details FROM sources').fetchone()[0])['independently_verified_sha256s'])
        finally:db.close()
    def test_provenance_is_hashed_without_embedding_contents(self):
        note=self.write('training.txt',b'private training notes')
        code,report=self.cli([self.ref,'--game','chess','--db',self.db.path,'--provenance',note])
        self.assertEqual(code,10);self.assertEqual(report['provenance_captures'][0]['sha256'],hashlib.sha256(note.read_bytes()).hexdigest())
        self.assertNotIn('private training notes',json.dumps(report));self.assertFalse(report['provenance_captures'][0]['contents_authenticated'])
    def test_invalid_provenance_is_an_error_not_an_accusation(self):
        code,report=self.cli([self.ref,'--game','chess','--db',self.db.path,'--provenance',self.root/'missing.txt'])
        self.assertEqual(code,2);self.assertEqual(report['status'],'error')
    def test_report_preserves_provenance_capture(self):
        note=self.write('training.txt',b'independent run notes');before=note.read_bytes()
        code,_=self.cli([self.ref,'--game','chess','--db',self.db.path,'--provenance',note,'--report',note])
        self.assertEqual(code,2);self.assertEqual(note.read_bytes(),before)
    def test_report_preserves_online_reference_index(self):
        online=self.root/'online.sqlite3'
        with mock.patch('chroma_guard.online.public_json',return_value=self.metadata()):
            code,_=self.cli([self.ref,'--game','chess','--db',self.db.path,'--online','--hf-repo','test/model','--online-max-repos','1','--online-db',online,'--report',online])
        self.assertEqual(code,2);other=Database(online)
        try:self.assertEqual(other.conn.execute('PRAGMA integrity_check').fetchone()[0],'ok')
        finally:other.close()
    def test_additional_database_count_bounded(self):
        args=[self.ref,'--game','chess','--db',self.db.path]
        for _ in range(33):args.extend(['--against-db',self.db.path])
        self.assertEqual(self.cli(args)[0],2)
    def test_repository_capture_supports_additional_comparisons(self):
        capture=self.write('capture.zip',archive([('weights/adapter_model.safetensors',self.ref.read_bytes())]))
        identity={'repository_url':'https://github.com/example/model','requested_commit':'a'*40}
        with mock.patch('chroma_guard.repository.fetch_public_repository',return_value=(capture,identity)):
            code,report=self.cli(['check-repo',identity['repository_url'],'--commit',identity['requested_commit'],'--game','chess','--db',self.db.path,'--against',self.ref,'--against-db',self.db.path])
        self.assertEqual(code,10);self.assertEqual(len(report['additional_comparisons']),2)
    def test_image_manifest_wrong_types_are_json_errors(self):
        for key in ('game','protocol','model_id'):
            image=self.write('bad-manifest.tar',saved_image([tar_archive([('app/submission.json',json.dumps({key:{}}).encode()),('app/adapter_model.safetensors',self.ref.read_bytes())])]))
            code,report=self.cli([image,'--game','chess','--db',self.db.path])
            self.assertEqual(code,2);self.assertEqual(report['status'],'error')
    def test_image_manifest_metadata_is_not_weight_evidence(self):
        image=self.write('valid.tar',saved_image([tar_archive([('app/submission.json',b'{"game":"triad-chess-v1"}'),('app/adapter_model.safetensors',self.ref.read_bytes())])]))
        code,report=self.cli([image,'--game','chess','--db',self.db.path])
        self.assertEqual(code,10);self.assertTrue(report['docker_context']['submission_manifests'])
        self.assertEqual(len(report['artifact_inventory']),1)
    def test_image_manifest_game_mismatch_is_rejected(self):
        image=self.write('mismatch.tar',saved_image([tar_archive([('app/submission.json',b'{"game":"triad-uno-v1"}'),('app/adapter_model.safetensors',self.ref.read_bytes())])]))
        self.assertEqual(self.cli([image,'--game','chess','--db',self.db.path])[0],2)
    def test_image_manifest_filename_cannot_hide_binary_weights(self):
        for member in ('app/submission.json','app/weights/submission.json'):
            image=self.write('hidden.tar',saved_image([tar_archive([(member,self.ref.read_bytes())])]))
            code,report=self.cli([image,'--game','chess','--db',self.db.path])
            self.assertEqual(code,10);self.assertIn('exact_bytes',{m['method'] for m in report['matches']})
    def test_image_manifest_size_is_bounded(self):
        image=self.write('large-manifest.tar',saved_image([tar_archive([('app/submission.json',b' '*65537),('app/adapter_model.safetensors',self.ref.read_bytes())])]))
        self.assertEqual(self.cli([image,'--game','chess','--db',self.db.path])[0],2)


if __name__=='__main__':unittest.main()
