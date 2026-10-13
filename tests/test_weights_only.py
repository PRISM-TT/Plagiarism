"""Weight-focused decisions: copied architecture/framework code is not a weight flag."""
import contextlib,io,json,tempfile,unittest
from pathlib import Path
import numpy as np
from test_checker import safetensors,policy_source,archive,tar_archive,saved_image
from chroma_guard.database import Database
from chroma_guard.fingerprints import scan
from chroma_guard.cli import main

class WeightsOnlyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.db=Database(self.root/'db.sqlite3',write=True)
        self.arr=np.random.default_rng(99172).normal(size=(32,32)).astype('<f4')
        self.weight=self.write('reference.safetensors',safetensors({'known':self.arr}))
        self.code=self.write('published.py',policy_source())
        self.db.add(scan(self.weight),{'id':'known-weight','game':'uno','label':'Published policy weights'})
        self.db.add(scan(self.code),{'id':'known-code','game':'uno','label':'Public architecture only'})
    def tearDown(self):self.db.close();self.tmp.cleanup()
    def write(self,name,data):p=self.root/name;p.write_bytes(data);return p
    def folder(self,known=False):
        p=self.root/'team';p.mkdir();(p/'weights').mkdir();(p/'weights/policy.safetensors').write_bytes(safetensors({'new':self.arr if known else self.arr+51}))
        (p/'agent.py').write_bytes(self.code.read_bytes());return p
    def check(self,p,**kwargs):return self.db.check(p,'uno',weights_only=True,**kwargs)
    def test_shared_github_code_with_fresh_weights_does_not_flag(self):
        report=self.check(self.folder());self.assertEqual(report['status'],'no_match_in_index');self.assertFalse(report['matches'])
    def test_changed_code_with_copied_weights_still_flags(self):
        p=self.folder(True);(p/'agent.py').write_bytes(b'print("completely different implementation")\n')
        report=self.check(p);self.assertEqual(report['status'],'review_required');self.assertTrue(all(ref['id']=='known-weight' for m in report['matches'] for ref in m['references']))
    def test_source_only_submission_is_inconclusive(self):
        p=self.root/'source';p.mkdir();(p/'agent.py').write_bytes(self.code.read_bytes())
        report=self.check(p);self.assertEqual(report['status'],'inconclusive');self.assertFalse(report['matches'])
    def test_source_placed_in_weights_folder_is_not_weight_evidence(self):
        p=self.folder();(p/'weights/architecture.py').write_bytes(self.code.read_bytes())
        self.assertEqual(self.check(p)['status'],'no_match_in_index')
    def test_model_metadata_repacked_values_match(self):
        p=self.write('renamed.safetensors',safetensors({'different_name':self.arr},{'training':'changed'}))
        report=self.check(p);self.assertIn('same_tensor_values',{m['method'] for m in report['matches']})
    def test_numpy_archive_changed_extension_supported(self):
        stream=io.BytesIO();np.savez(stream,known=self.arr)
        ref=self.write('known.npz',stream.getvalue());self.db.add(scan(ref),{'id':'npz','game':'uno','label':'NPZ weights'})
        renamed=self.write('renamed.bin',stream.getvalue());self.assertEqual(self.check(renamed)['status'],'review_required')
    def test_extensionless_hdf5_reference_repacked_and_renamed(self):
        import h5py
        def payload(name,metadata):
            stream=io.BytesIO()
            with h5py.File(stream,'w') as h:
                h.create_dataset(name,data=self.arr);h.attrs['metadata']=metadata
            return stream.getvalue()
        ref=self.write('neural_network_model',payload('old','original'))
        fps=scan(ref);self.assertTrue(fps[0].complete);self.assertEqual(fps[0].kind,'weights')
        self.db.add(fps,{'id':'hdf5','game':'uno','label':'Extensionless HDF5 model'})
        changed=self.write('team.bin',payload('renamed','new'))
        self.assertIn('same_tensor_values',{m['method'] for m in self.check(changed)['matches']})
    def test_renamed_hdf5_still_rejects_external_links(self):
        import h5py
        stream=io.BytesIO()
        with h5py.File(stream,'w') as h:
            h.create_dataset('valid',data=self.arr)
            h['external']=h5py.ExternalLink('outside.h5','/weights')
        report=self.check(self.write('model_without_extension',stream.getvalue()))
        self.assertEqual(report['status'],'inconclusive');self.assertFalse(report['matches'])
    def test_pytorch_file_input_supported(self):
        data=archive([('archive/data.pkl',b'opaque metadata'),('archive/data/0',self.arr.tobytes())])
        ref=self.write('published.pt',data);self.db.add(scan(ref),{'id':'pt','game':'uno','label':'PyTorch weights'})
        self.assertEqual(self.check(ref)['status'],'review_required')
    def test_declared_weight_outside_folder_selected(self):
        p=self.root/'declared';p.mkdir();(p/'custom').mkdir();(p/'custom/policy.safetensors').write_bytes(self.weight.read_bytes())
        (p/'submission.json').write_text(json.dumps({'game':'triad-uno-v1','models':['custom/policy.safetensors']}))
        self.assertEqual(self.check(p)['status'],'review_required')
    def test_missing_declared_file_prevents_clean_result(self):
        p=self.folder();(p/'submission.json').write_text(json.dumps({'game':'triad-uno-v1','models':['weights/missing.pt']}))
        self.assertEqual(self.check(p)['status'],'inconclusive')
    def test_unsafe_declared_path_rejected(self):
        p=self.folder();(p/'submission.json').write_text(json.dumps({'game':'triad-uno-v1','models':['../outside.pt']}))
        with self.assertRaisesRegex(ValueError,'unsafe declared'):self.check(p)
    def test_model_symlink_rejected(self):
        p=self.folder()
        # A root symlink is covered independently of OS symlink creation permissions.
        from unittest.mock import patch
        with patch.object(Path,'is_symlink',return_value=True):
            with self.assertRaises(ValueError):self.check(p)
    def test_source_archive_skips_unrelated_code(self):
        files=[('submission.json',b'{"game":"triad-uno-v1","models":[]}'),('agent.py',self.code.read_bytes()),('weights/fresh.safetensors',safetensors({'new':self.arr+17}))]
        p=self.write('source.tar',tar_archive(files));report=self.check(p)
        self.assertEqual(report['status'],'no_match_in_index');self.assertEqual(report['coverage']['inspected_artifacts'],1)
    def test_source_zip_skips_unrelated_code(self):
        files=[('checkout/submission.json',b'{"game":"triad-uno-v1","models":[]}'),('checkout/agent.py',self.code.read_bytes()),('checkout/weights/copied.safetensors',self.weight.read_bytes())]
        self.assertEqual(self.check(self.write('source.zip',archive(files)))['status'],'review_required')
    def test_saved_image_scans_weights_not_source(self):
        p=self.write('image.tar',saved_image([tar_archive([('app/agent.py',self.code.read_bytes()),('app/weights/fresh.safetensors',safetensors({'new':self.arr+17}))])]))
        self.assertEqual(self.check(p)['status'],'no_match_in_index')
    def test_unsupported_weights_are_inconclusive(self):
        p=self.folder();(p/'weights/unknown.model').write_bytes(b'unsupported payload')
        self.assertEqual(self.check(p)['status'],'inconclusive')
    def test_source_reference_cannot_flag_opaque_weight_bytes(self):
        p=self.write('disguised.bin',self.code.read_bytes())
        report=self.check(p);self.assertFalse(report['matches']);self.assertEqual(report['status'],'inconclusive')
    def test_cli_defaults_to_weights_only(self):
        p=self.folder();out=io.StringIO()
        with contextlib.redirect_stdout(out):code=main([str(p),'--game','uno','--db',str(self.db.path)])
        self.assertEqual(code,0);self.assertEqual(json.loads(out.getvalue())['comparison_mode'],'weights_only')
    def test_legacy_source_mode_requires_opt_in(self):
        p=self.folder();out=io.StringIO()
        with contextlib.redirect_stdout(out):code=main([str(p),'--game','uno','--include-code','--db',str(self.db.path)])
        self.assertEqual(code,10);self.assertEqual(json.loads(out.getvalue())['comparison_mode'],'code_and_weights')
    def test_same_pytorch_metadata_with_different_weights_does_not_flag(self):
        metadata=b'architecture reused but no tensor data here'
        original=self.write('original.pt',archive([('archive/data.pkl',metadata),('archive/data/0',self.arr.tobytes())]))
        self.db.add(scan(original),{'id':'torch','game':'uno','label':'Published Torch weights'})
        changed=self.write('changed.pt',archive([('archive/data.pkl',metadata),('archive/data/0',(self.arr+87).tobytes())]))
        report=self.check(changed);self.assertFalse(report['matches']);self.assertEqual(report['status'],'inconclusive')
    def test_pytorch_metadata_alone_is_not_weight_copy_evidence(self):
        metadata=b'x'*512
        original=self.write('original.pt',archive([('archive/data.pkl',metadata),('archive/data/0',self.arr.tobytes())]))
        self.db.add(scan(original),{'id':'torch','game':'uno','label':'Published Torch weights'})
        report=self.check(self.write('metadata.pkl',metadata));self.assertFalse(report['matches'])
    def test_shared_zero_bias_buffers_with_fresh_torch_weights_not_flagged(self):
        common=[('archive/data.pkl',b'same architecture'),('archive/data/1',bytes(512)),('archive/data/2',bytes(1024))]
        ref=self.write('with-zero-bias.pt',archive(common+[('archive/data/0',self.arr.tobytes())]));self.db.add(scan(ref),{'id':'zero-bias','game':'uno','label':'Torch weights'})
        p=self.write('fresh-zero-bias.pt',archive(common+[('archive/data/0',(self.arr+29).tobytes())]))
        self.assertFalse(self.check(p)['matches'])
    def test_small_numeric_model_repacked_values_supported(self):
        ref=self.write('tiny.safetensors',safetensors({'a':np.array([.7,.8,.9],dtype='<f4')}));self.db.add(scan(ref),{'id':'tiny','game':'uno','label':'Small model'})
        changed=self.write('tiny_repacked.safetensors',safetensors({'new':np.array([.7,.8,.9],dtype='<f4')},{'run':'changed'}))
        self.assertIn('same_tensor_values',{m['method'] for m in self.check(changed)['matches']})
    def test_linear_json_weights_match_numpy_export_and_renamed_json(self):
        values=[.45168,-.428828,.002756,-.023787,-.022438,.669263,.014769,-.146659,-.183678,-.391579]
        data={'weights':values,'features':['feature_'+str(i) for i in range(len(values))]}
        ref=self.write('learned_weights.json',json.dumps(data).encode())
        fps=scan(ref);self.assertTrue(fps[0].complete);self.assertEqual(fps[0].kind,'weights')
        self.db.add(fps,{'id':'linear','game':'uno','label':'Published linear policy'})
        stream=io.BytesIO();np.save(stream,np.asarray(values,dtype='<f8'))
        for file in [self.write('linear.npy',stream.getvalue()),self.write('renamed.bin',json.dumps({**data,'metadata':'new'},sort_keys=True).encode())]:
            report=self.check(file)
            self.assertTrue(any(m['method']=='same_tensor_values' and any(r['id']=='linear' for r in m['references']) for m in report['matches']))
        data['weights']=[v+11 for v in values]
        self.assertEqual(self.check(self.write('fresh_linear.json',json.dumps(data).encode()))['status'],'no_match_in_index')
    def test_invalid_linear_json_weights_are_inconclusive(self):
        invalid=[{'weights':[1.,True],'features':['a','b']},
                 {'weights':[float('nan')],'features':['a']},
                 {'weights':[1.,2.],'features':['a']},
                 {'weights':[1.,2.],'features':['a','a']},
                 {'weights':[[1.]],'features':['a']},
                 {'weights':[{'__reduce__':'os.system'}],'features':['a']}]
        for n,data in enumerate(invalid):
            with self.subTest(n=n):
                report=self.check(self.write('invalid_'+str(n)+'.json',json.dumps(data).encode()))
                self.assertEqual(report['status'],'inconclusive');self.assertFalse(report['matches'])
    def test_linear_json_duplicate_keys_rejected(self):
        data=b'{"weights":[1.0],"weights":[2.0],"features":["a"]}'
        report=self.check(self.write('duplicate.bin',data))
        self.assertEqual(report['status'],'inconclusive');self.assertFalse(report['matches'])
    def test_cli_add_indexes_weights_without_copied_source(self):
        p=self.folder(True);private=self.root/'private.sqlite3';out=io.StringIO()
        with contextlib.redirect_stdout(out):code=main(['add',str(p),'--game','uno','--id','team','--label','Team','--db',str(private)])
        self.assertEqual(code,0)
        db=Database(private)
        try:
            self.assertEqual(db.stats()['unique_weight_artifacts'],1)
            self.assertFalse(db.check(self.code,'uno')['matches'])
        finally:db.close()
    def test_cli_add_rejects_source_only_capture(self):
        out=io.StringIO()
        with contextlib.redirect_stdout(out):code=main(['add',str(self.code),'--game','uno','--id','code','--label','Code','--db',str(self.root/'empty.sqlite3')])
        self.assertEqual(code,2);self.assertIn('No model-weight',json.loads(out.getvalue())['error'])
