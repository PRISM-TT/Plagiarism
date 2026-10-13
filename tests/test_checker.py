"""Adversarial functional tests; no model code or pickle is executed."""
import contextlib,hashlib,io,json,os,pickle,struct,subprocess,sys,tarfile,tempfile,unittest,zipfile
from pathlib import Path
from unittest import mock
import numpy as np
from chroma_guard.database import Database
from chroma_guard.fingerprints import Budget,fingerprint,scan,scan_bytes,source_features
from chroma_guard.cli import main
from chroma_guard.acquire import download,sync

def safetensors(arrays,metadata=None):
    header={}; raw=bytearray()
    for name,arr in arrays.items():
        arr=np.asarray(arr,dtype='<f4'); start=len(raw); raw.extend(arr.tobytes())
        header[name]={'dtype':'F32','shape':list(arr.shape),'data_offsets':[start,len(raw)]}
    if metadata: header['__metadata__']=metadata
    h=json.dumps(header,separators=(',',':')).encode(); h+=b' '*((-len(h))%8)
    return struct.pack('<Q',len(h))+h+raw

def archive(members,compress=zipfile.ZIP_STORED):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=compress) as z:
        for k,v in members: z.writestr(k,v)
    return buf.getvalue()

def tar_archive(members,gzip=False):
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz' if gzip else 'w') as t:
        for name,value in members:
            if isinstance(value,tarfile.TarInfo): t.addfile(value); continue
            item=tarfile.TarInfo(name); item.size=len(value); t.addfile(item,io.BytesIO(value))
    return buf.getvalue()

def saved_image(layers,workdir='/app'):
    config=json.dumps({'config':{'WorkingDir':workdir}}).encode()
    name=hashlib.sha256(config).hexdigest()+'.json'
    names=[f'layer{i}/layer.tar' for i in range(len(layers))]
    manifest=json.dumps([{'Config':name,'RepoTags':['team:submission'],'Layers':names}]).encode()
    return tar_archive([('manifest.json',manifest),(name,config),*zip(names,layers)])

def oci_image(layer):
    files=[]
    def blob(data,media):
        sha=hashlib.sha256(data).hexdigest(); files.append(('blobs/sha256/'+sha,data))
        return {'digest':'sha256:'+sha,'size':len(data),'mediaType':media}
    config=blob(json.dumps({'config':{'WorkingDir':'/app'}}).encode(),'application/vnd.oci.image.config.v1+json')
    layer_desc=blob(layer,'application/vnd.oci.image.layer.v1.tar')
    manifest=blob(json.dumps({'schemaVersion':2,'config':config,'layers':[layer_desc]}).encode(),'application/vnd.oci.image.manifest.v1+json')
    return tar_archive([('oci-layout',b'{"imageLayoutVersion":"1.0.0"}'),('index.json',json.dumps({'schemaVersion':2,'manifests':[manifest]}).encode()),*files])

def policy_source(name='choose',variable='state'):
    # Distinctive literals prevent this from being a boilerplate-only test.
    return ('def '+name+'('+variable+'):\n'+''.join(f'    {variable}[{i}] = ({variable}[{i}] * {i+3} + {i*i+17}) % {i+101}\n' for i in range(35))+'    return '+variable+'\n').encode()

class CheckerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.db=Database(self.root/'db.sqlite3',write=True)
        self.arr=np.random.default_rng(812).normal(size=(32,32)).astype('<f4')
        self.original=self.write('original.safetensors',safetensors({'policy.weight':self.arr}))
        self.db.add(scan(self.original),{'id':'reference','game':'uno','label':'verified policy','license':'MIT','category':'foss_reference'})
    def tearDown(self): self.db.close(); self.tmp.cleanup()
    def write(self,name,data):
        path=self.root/name; path.write_bytes(data); return path
    def methods(self,path,game='uno',**kwargs):
        return {m['method'] for m in self.db.check(path,game,**kwargs)['matches']}
    def test_exact_copy_renamed_file(self):
        copy=self.write('renamed.bin',self.original.read_bytes())
        self.assertIn('exact_bytes',self.methods(copy))
    def test_metadata_change_preserves_weights(self):
        copy=self.write('metadata.safetensors',safetensors({'renamed.layer':self.arr},{'training_run':'changed'}))
        self.assertNotEqual(hashlib.sha256(copy.read_bytes()).hexdigest(),hashlib.sha256(self.original.read_bytes()).hexdigest())
        self.assertIn('same_tensor_values',self.methods(copy))
    def test_tensor_order_and_names_ignored(self):
        first=self.write('first.safetensors',safetensors({'a':self.arr,'b':self.arr+1}))
        second=self.write('second.safetensors',safetensors({'z':self.arr+1,'x':self.arr}))
        self.db.add(scan(first),{'id':'two','game':'uno','label':'two tensors'})
        self.assertIn('same_tensor_values',self.methods(second))
    def test_small_noise_detected_as_sampled_evidence(self):
        copy=self.write('noise.safetensors',safetensors({'policy.weight':self.arr+np.float32(1e-4)}))
        methods=self.methods(copy)
        self.assertIn('sampled_weight_similarity',methods)
        self.assertNotIn('same_tensor_values',methods)
    def test_independent_same_architecture_not_flagged(self):
        arr=np.random.default_rng(11).normal(size=self.arr.shape).astype('<f4')
        p=self.write('independent.safetensors',safetensors({'policy.weight':arr}))
        report=self.db.check(p,'uno')
        self.assertEqual(report['status'],'no_match_in_index'); self.assertIsNone(report['plagiarism_verdict'])
    def test_game_filter(self): self.assertFalse(self.methods(self.original,'bluff'))
    def test_exclude_own_source(self): self.assertFalse(self.methods(self.original,exclude_source='reference'))
    def test_foss_filter(self):
        p=self.write('public.safetensors',safetensors({'p':self.arr+4}))
        self.db.add(scan(p),{'id':'unlicensed','game':'uno','label':'unknown license'})
        self.assertIn('exact_bytes',self.methods(p))
        self.assertFalse(self.methods(p,foss_only=True))
        self.assertEqual(self.db.stats('uno',True)['sources'],1)
    def test_partial_tensor_reuse(self):
        p=self.write('partial.safetensors',safetensors({'p':self.arr,'new':self.arr+5}))
        self.assertIn('shared_tensor',self.methods(p))
    def test_source_rename_and_comments(self):
        a=self.write('agent.py',policy_source()); b=self.write('renamed.py',b'# added explanation\n'+policy_source('select_move','observation'))
        self.db.add(scan(a),{'id':'source','game':'uno','label':'code'})
        self.assertIn('source_similarity',self.methods(b))
    def test_short_source_not_similarity_evidence(self):
        self.assertEqual(source_features(b'def f(x):\n    return x\n','.py'),[])
    def test_distinct_source_not_flagged(self):
        a=self.write('a.py',policy_source()); self.db.add(scan(a),{'id':'source','game':'uno','label':'code'})
        b=self.write('b.py',('class Different:\n'+''.join(f'    member_{i} = "literal-{i}-abc"\n' for i in range(80))).encode())
        self.assertNotIn('source_similarity',self.methods(b))
    def test_notebook_code_without_output(self):
        text=policy_source().decode()
        p=self.write('agent.ipynb',json.dumps({'cells':[{'cell_type':'code','source':text.splitlines(True),'outputs':[{'text':'fake'}]}]}).encode())
        self.assertEqual(scan(p)[0].features['source'],source_features(text.encode(),'.py'))
    def test_cpp_identifiers_and_comments(self):
        a=('int policy(int state) {\n'+''.join(f'state = (state * {i+3} + {i+20}) % {i+101};\n' for i in range(35))+'return state; }').encode()
        b=a.replace(b'policy',b'select').replace(b'state',b'observation')+b'\n// comment'
        self.assertEqual(source_features(a,'.cpp'),source_features(b,'.cpp'))
    def test_zip_repacked_submission(self):
        a=self.write('original.zip',archive([('nested/agent.safetensors',self.original.read_bytes())]))
        b=self.write('changed.zip',archive([('renamed/model.safetensors',self.original.read_bytes())],zipfile.ZIP_DEFLATED))
        self.db.add(scan(a),{'id':'zip','game':'uno','label':'zip reference'})
        self.assertIn('exact_bytes',self.methods(b))
    def test_pytorch_storage_without_pickle_execution(self):
        a=self.write('a.pt',archive([('old/data.pkl',b'not a runnable pickle'),('old/data/0',self.arr.tobytes())]))
        b=self.write('b.pt',archive([('new/data.pkl',b'changed metadata'),('new/data/9',self.arr.tobytes())],zipfile.ZIP_DEFLATED))
        self.db.add(scan(a),{'id':'pt','game':'uno','label':'storage reference'})
        self.assertIn('same_pytorch_storage',self.methods(b))
        self.assertFalse(self.db.check(b,'uno')['coverage']['tensor_inspection_complete'])
    def test_extensionless_pytorch(self):
        p=self.write('checkpoint_15000',archive([('archive/data.pkl',b'not executed'),('archive/data/0',self.arr.tobytes())]))
        self.assertEqual(scan(p)[0].kind,'pytorch_archive')
    def test_malicious_pickle_not_executed(self):
        sentinel=self.root/'should_not_exist'
        class Exploit:
            def __reduce__(self): return (eval,(f"__import__('pathlib').Path({str(sentinel)!r}).write_text('executed')",))
        p=self.write('evil.pkl',pickle.dumps(Exploit()))
        report=self.db.check(p,'uno')
        self.assertFalse(sentinel.exists()); self.assertEqual(report['status'],'inconclusive')
    def test_numpy_object_array_rejected(self):
        buf=io.BytesIO(); np.save(buf,np.array([{'key':'value'}],dtype=object))
        fp=fingerprint(buf.getvalue(),'bad.npy')
        self.assertFalse(fp.complete); self.assertTrue(fp.issues)
    def test_numpy_reencoding(self):
        a=self.root/'a.npy'; b=self.root/'b.npz'
        np.save(a,self.arr); np.savez_compressed(b,renamed=self.arr)
        self.db.add(scan(a),{'id':'numpy','game':'uno','label':'numpy'})
        self.assertIn('same_tensor_values',self.methods(b))
    def test_numpy_big_endian_equivalence(self):
        buf=io.BytesIO(); np.save(buf,self.arr.astype('>f4'))
        p=self.write('big_endian.npy',buf.getvalue())
        self.assertIn('same_tensor_values',self.methods(p))
    def test_numpy_false_shape_rejected(self):
        buf=io.BytesIO(); np.lib.format.write_array_header_1_0(buf,{'descr':'<f4','fortran_order':False,'shape':(10**12,)})
        fp=fingerprint(buf.getvalue(),'huge.npy'); self.assertFalse(fp.complete); self.assertTrue(fp.issues)
    def test_archive_traversal_rejected_without_extraction(self):
        p=self.write('unsafe.zip',archive([('../escaped.py',policy_source())]))
        fp=scan(p)[0]; self.assertTrue(any('unsafe' in x for x in fp.issues))
        self.assertFalse((self.root.parent/'escaped.py').exists())
    def test_duplicate_archive_member_rejected(self):
        with __import__('warnings').catch_warnings():
            __import__('warnings').simplefilter('ignore')
            p=self.write('dup.zip',archive([('agent.py',policy_source()),('agent.py',policy_source())]))
        self.assertTrue(scan(p)[0].issues)
    def test_zip_bomb_declared_expansion(self):
        p=self.write('large.zip',archive([('big.bin',b'0'*4096)],zipfile.ZIP_DEFLATED))
        with mock.patch('chroma_guard.fingerprints.MAX_TOTAL',1024):
            self.assertTrue(any('expansion limit' in x for x in scan(p)[0].issues))
    def test_archive_depth_bound(self):
        data=policy_source()
        for i in range(6): data=archive([('nested.zip',data)])
        p=self.write('deep.zip',data)
        self.assertTrue(any('nesting limit' in issue for fp in scan(p) for issue in fp.issues))
    def test_safetensors_truncated_header(self):
        self.assertTrue(fingerprint(struct.pack('<Q',10**9),'bad.safetensors').issues)
    def test_safetensors_overlap_rejected(self):
        h={'a':{'dtype':'F32','shape':[256],'data_offsets':[0,1024]},'b':{'dtype':'F32','shape':[256],'data_offsets':[0,1024]}}
        raw=json.dumps(h).encode(); fp=fingerprint(struct.pack('<Q',len(raw))+raw+b'\0'*1024,'bad.safetensors')
        self.assertFalse(fp.complete); self.assertTrue(fp.issues)
    def test_low_entropy_chunks_ignored(self): self.assertFalse(fingerprint(b'\0'*200000,'zero.bin').features.get('block'))
    def test_partial_binary_reuse(self):
        data=np.random.default_rng(19).integers(0,256,size=65536*4,dtype='u1').tobytes()
        a=self.write('model.bin',data); b=self.write('changed.bin',data[:65536*3]+b'changed'+data[65536*3:])
        self.db.add(scan(a),{'id':'binary','game':'uno','label':'opaque'})
        self.assertIn('shared_binary_blocks',self.methods(b))
    def test_opaque_no_match_is_inconclusive(self):
        self.assertEqual(self.db.check(self.write('unknown.joblib',b'unknown payload'),'uno')['status'],'inconclusive')
    def test_repeated_index_deduplicates(self):
        before=self.db.stats(); self.db.add(scan(self.original),{'id':'reference','game':'uno','label':'updated','license':'MIT','category':'foss_reference'})
        self.assertEqual(before['unique_artifacts'],self.db.stats()['unique_artifacts'])
    def test_same_bytes_multiple_origins_retained(self):
        self.db.add(scan(self.original),{'id':'team2','game':'uno','label':'second team'})
        report=self.db.check(self.original,'uno',exclude_source='reference')
        self.assertTrue(report['matches']); self.assertTrue(all(r['id']=='team2' for m in report['matches'] for r in m['references']))
    def test_missing_submission_json_error(self):
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf): code=main(['check',str(self.root/'missing.pt'),'--game','uno','--db',str(self.db.path)])
        self.assertEqual(code,2); self.assertEqual(json.loads(buf.getvalue())['status'],'error')
    def test_filename_shorthand_and_exit_codes(self):
        for path,expected in [(self.original,10),(self.write('opaque.pkl',b'bad'),20),
            (self.write('fresh.safetensors',safetensors({'policy.weight':self.arr+10})),0)]:
            buf=io.StringIO()
            with contextlib.redirect_stdout(buf): code=main([str(path),'--game','uno','--db',str(self.db.path)])
            self.assertEqual(code,expected); self.assertIn('status',json.loads(buf.getvalue()))
    def test_db_readonly(self):
        db=Database(self.db.path)
        try:
            with self.assertRaises(__import__('sqlite3').OperationalError): db.conn.execute("DELETE FROM sources")
        finally: db.close()
    def test_match_limit_reports_truncation(self):
        self.db.add(scan(self.write('agent.py',policy_source())),{'id':'source','game':'uno','label':'source'})
        folder=self.root/'package'; folder.mkdir(); (folder/'a.safetensors').write_bytes(self.original.read_bytes()); (folder/'a.py').write_bytes(policy_source())
        report=self.db.check(folder,'uno',limit=1)
        self.assertEqual(len(report['matches']),1); self.assertTrue(report['matches_truncated'])
    def test_empty_submission_rejected(self):
        folder=self.root/'empty'; folder.mkdir()
        with self.assertRaises(ValueError): self.db.check(folder,'uno')
    def test_missing_db_rejected(self):
        with self.assertRaises(ValueError): Database(self.root/'missing.sqlite3')
    def test_chess_sdk_manifest_not_misclassified(self):
        folder=self.root/'chess_entry'; folder.mkdir()
        (folder/'submission.json').write_text(json.dumps({'protocol':'chess.v1','model_id':'approved','adapter':None,'harness_config':{}}))
        with self.assertRaisesRegex(ValueError,'Chess SDK'): self.db.check(folder,'uno')
    def test_chess_zip_manifest_rejected(self):
        p=self.write('chess.zip',archive([('checkout/submission.json',json.dumps({'protocol':'chess.v1'}).encode())]))
        with self.assertRaisesRegex(ValueError,'Chess SDK'): self.db.check(p,'bluff')
    def test_game_manifest_mismatch(self):
        folder=self.root/'sdk'; folder.mkdir()
        (folder/'submission.json').write_text(json.dumps({'game':'triad-bluff-v1'}))
        with self.assertRaisesRegex(ValueError,'differs'): self.db.check(folder,'uno')
    def test_empty_uno_model_list_not_compliance_verdict(self):
        folder=self.root/'sdk'; folder.mkdir()
        (folder/'submission.json').write_text(json.dumps({'game':'triad-uno-v1','models':[]}))
        (folder/'agent.py').write_bytes(policy_source())
        report=self.db.check(folder,'uno')
        self.assertEqual(report['sdk_contract']['declared_models'],[])
        self.assertTrue(any('ML compliance' in w for w in report['warnings']))
    def test_exact_starter_source_exempt_and_modified_source_scanned(self):
        a=self.write('starter.py',policy_source()); sha=hashlib.sha256(a.read_bytes()).hexdigest()
        self.db.add(scan(a),{'id':'sdk','game':'uno','label':'sdk source'})
        with mock.patch('chroma_guard.database.starter_hashes',return_value={sha}):
            report=self.db.check(a,'uno')
            self.assertFalse(report['matches']); self.assertEqual(len(report['exempt_sdk_source']),1)
            changed=self.write('modified.py',a.read_bytes()+b'\n# modified\n')
            report=self.db.check(changed,'uno')
            self.assertFalse(report['exempt_sdk_source']); self.assertIn('source_similarity',{m['method'] for m in report['matches']})
    def test_starter_allowlist_never_exempts_weights(self):
        sha=hashlib.sha256(self.original.read_bytes()).hexdigest()
        with mock.patch('chroma_guard.database.starter_hashes',return_value={sha}):
            self.assertIn('exact_bytes',self.methods(self.original))
    def test_lfs_pointer_makes_inspection_inconclusive(self):
        folder=self.root/'lfs'; folder.mkdir()
        (folder/'agent.py').write_bytes(policy_source())
        (folder/'model.pt').write_text('version https://git-lfs.github.com/spec/v1\noid sha256:'+'0'*64+'\nsize 1000\n')
        self.assertEqual(self.db.check(folder,'uno')['status'],'inconclusive')
    def test_malformed_notebook_reported(self):
        p=self.write('bad.ipynb',b'[]')
        self.assertEqual(self.db.check(p,'uno')['status'],'inconclusive')
    def test_dockerfile_with_context_finds_packaged_model_without_build(self):
        folder=self.root/'context'; folder.mkdir()
        recipe=folder/'Dockerfile'; recipe.write_text('FROM python:3.11\nCOPY . /app\nRUN touch SHOULD_NOT_EXECUTE\n')
        (folder/'model.safetensors').write_bytes(self.original.read_bytes())
        report=self.db.check(recipe,'uno',context=folder)
        self.assertIn('exact_bytes',{m['method'] for m in report['matches']})
        self.assertFalse(report['docker_context']['build_executed'])
        self.assertFalse((folder/'SHOULD_NOT_EXECUTE').exists())
    def test_dockerfile_alone_is_inconclusive(self):
        recipe=self.write('Dockerfile',b'FROM scratch\nCOPY model.pt /app/model.pt\n')
        report=self.db.check(recipe,'uno')
        self.assertEqual(report['status'],'inconclusive')
        self.assertEqual(report['docker_context']['inspection'],'recipe_only')
    def test_saved_image_final_model_detected(self):
        p=self.write('agent.tar',saved_image([tar_archive([('app/weights/policy.safetensors',self.original.read_bytes())])]))
        report=self.db.check(p,'uno')
        self.assertIn('exact_bytes',{m['method'] for m in report['matches']})
        self.assertEqual(report['docker_context']['layer_count'],1)
        self.assertFalse(report['docker_context']['container_executed'])
    def test_default_image_scan_finds_sibling_weights_outside_sdk_workdir(self):
        p=self.write('sibling.tar',saved_image([tar_archive([
            ('app/sdk/launcher.py',b'pass\n'),
            ('app/public-project/policy.safetensors',self.original.read_bytes())])],workdir='/app/sdk'))
        report=self.db.check(p,'uno')
        self.assertIn('exact_bytes',{m['method'] for m in report['matches']})
        self.assertEqual(report['docker_context']['selected_roots'],['/app'])
    def test_default_image_scan_finds_renamed_public_source_in_sibling(self):
        ref=self.write('public.py',policy_source())
        self.db.add(scan(ref),{'id':'public-code','game':'bluff','label':'Public learning code'})
        p=self.write('source-sibling.tar',saved_image([tar_archive([
            ('app/sdk/launcher.py',b'pass\n'),
            ('app/project/agent.py',policy_source('select_action','observation'))])],workdir='/app/sdk'))
        report=self.db.check(p,'bluff')
        self.assertEqual(report['status'],'review_required')
        self.assertIn('source_similarity',{m['method'] for m in report['matches']})
    def test_default_image_scan_keeps_weight_roots_with_custom_workdir(self):
        p=self.write('outside.tar',saved_image([tar_archive([
            ('opt/launcher/readme.txt',b'launcher'),
            ('models/policy.safetensors',self.original.read_bytes())])],workdir='/opt/launcher'))
        self.assertIn('exact_bytes',self.methods(p))
    def test_explicit_image_root_still_restricts_sibling_inspection(self):
        p=self.write('explicit.tar',saved_image([tar_archive([
            ('app/sdk/launcher.py',b'pass\n'),
            ('app/project/policy.safetensors',self.original.read_bytes())])],workdir='/app/sdk'))
        report=self.db.check(p,'uno',image_roots=['/app/sdk'])
        self.assertFalse(report['matches'])
        self.assertGreater(report['docker_context']['uninspected_regular_files'],0)
    def test_go_policy_renaming_detected(self):
        def source(name,param):
            body=''.join(f'{param}[{i}] = ({param}[{i}] * {i+3} + {i*i+17}) % {i+101};\n' for i in range(35))
            return ('package policy\nfunc '+name+'('+param+' []int) int {\n'+body+'return '+param+'[0]\n}\n').encode()
        a=self.write('policy.go',source('choose','values'))
        b=self.write('renamed.go',source('decide','input'))
        self.db.add(scan(a),{'id':'go-policy','game':'bluff','label':'Go policy'})
        self.assertIn('source_similarity',self.methods(b,game='bluff'))
    def test_saved_image_cli_cross_team_index_uses_final_payloads(self):
        lower=tar_archive([('app/old.safetensors',self.original.read_bytes())])
        arr=self.arr+100
        upper=tar_archive([('app/.wh.old.safetensors',b''),('app/new.safetensors',safetensors({'weight':arr}))])
        p=self.write('team.tar',saved_image([lower,upper])); buf=io.StringIO()
        private=self.root/'teams.sqlite3'
        with contextlib.redirect_stdout(buf):
            code=main(['add',str(p),'--game','uno','--id','team-a','--label','Team A','--include-code','--db',str(private)])
        result=json.loads(buf.getvalue()); self.assertEqual(code,0)
        self.assertFalse(result['docker_context']['container_executed'])
        other=self.write('team-b.safetensors',safetensors({'renamed':arr}))
        db=Database(private)
        try:
            self.assertIn('same_tensor_values',{m['method'] for m in db.check(other,'uno')['matches']})
            self.assertFalse(db.check(self.original,'uno')['matches'])
        finally: db.close()
    def test_saved_image_deleted_model_does_not_match(self):
        lower=tar_archive([('app/model.safetensors',self.original.read_bytes())])
        upper=tar_archive([('app/.wh.model.safetensors',b''),('app/fresh.py',b'print("new unrelated policy")')])
        p=self.write('deleted.tar',saved_image([lower,upper]))
        self.assertFalse(self.db.check(p,'uno')['matches'])
    def test_saved_image_replaced_model_uses_upper_layer(self):
        lower=tar_archive([('app/model.safetensors',self.original.read_bytes())])
        upper=tar_archive([('app/model.safetensors',safetensors({'weight':self.arr+100}))])
        p=self.write('replaced.tar',saved_image([lower,upper]))
        self.assertFalse(self.db.check(p,'uno')['matches'])
    def test_saved_image_opaque_directory_preserves_same_layer_files(self):
        lower=tar_archive([('app/models/old.safetensors',self.original.read_bytes())])
        upper=tar_archive([('app/models/new.safetensors',safetensors({'weight':self.arr+100})),('app/models/.wh..wh..opq',b'')])
        p=self.write('opaque_dir.tar',saved_image([lower,upper]))
        report=self.db.check(p,'uno')
        self.assertFalse(report['matches']); self.assertEqual(report['coverage']['inspected_artifacts'],1)
    def test_saved_image_links_resolve_inside_image_only(self):
        link=tarfile.TarInfo('app/model.safetensors'); link.type=tarfile.SYMTYPE; link.linkname='/opt/model.safetensors'
        layer=tar_archive([('opt/model.safetensors',self.original.read_bytes()),('app/model.safetensors',link)])
        p=self.write('link.tar',saved_image([layer]))
        self.assertIn('exact_bytes',self.methods(p))
    def test_saved_image_link_escape_does_not_read_host(self):
        link=tarfile.TarInfo('app/model.safetensors'); link.type=tarfile.SYMTYPE; link.linkname='../../private.safetensors'
        p=self.write('escape.tar',saved_image([tar_archive([('app/model.safetensors',link)])]))
        report=self.db.check(p,'uno'); self.assertFalse(report['matches'])
        self.assertEqual(report['status'],'inconclusive'); self.assertTrue(report['docker_context']['warnings'])
    def test_saved_image_root_traversal_rejected(self):
        p=self.write('unsafe.tar',saved_image([tar_archive([('../escape.py',policy_source())])]))
        with self.assertRaisesRegex(ValueError,'unsafe'): self.db.check(p,'uno')
    def test_saved_image_compressed_layer_supported(self):
        p=self.write('compressed.tar',saved_image([tar_archive([('app/model.safetensors',self.original.read_bytes())],gzip=True)]))
        self.assertIn('exact_bytes',self.methods(p))
    def test_saved_image_game_mismatch_rejected(self):
        p=self.write('bluff.tar',saved_image([tar_archive([('app/submission.json',json.dumps({'game':'triad-bluff-v1'}).encode())])]))
        with self.assertRaisesRegex(ValueError,'differs'): self.db.check(p,'uno')
    def test_saved_image_explicit_model_root(self):
        p=self.write('custom.tar',saved_image([tar_archive([('custom/policy.safetensors',self.original.read_bytes())])]))
        self.assertFalse(self.db.check(p,'uno')['matches'])
        self.assertIn('exact_bytes',self.methods(p,image_roots=['/custom']))
    def test_saved_image_corruption_returns_json_error(self):
        p=self.write('bad.tar',b'not a saved image'); buf=io.StringIO()
        with contextlib.redirect_stdout(buf): code=main([str(p),'--game','uno','--db',str(self.db.path)])
        self.assertEqual(code,2); self.assertEqual(json.loads(buf.getvalue())['status'],'error')
    def test_oci_archive_final_model_detected(self):
        p=self.write('oci.tar',oci_image(tar_archive([('app/model.safetensors',self.original.read_bytes())])))
        report=self.db.check(p,'uno')
        self.assertIn('exact_bytes',{m['method'] for m in report['matches']})
        self.assertEqual(report['docker_context']['format'],'oci_archive')
    def test_oci_blob_hash_mismatch_rejected(self):
        raw=oci_image(tar_archive([('app/model.safetensors',self.original.read_bytes())])); files=[]
        with tarfile.open(fileobj=io.BytesIO(raw)) as t:
            for item in t:
                data=t.extractfile(item).read()
                if item.name.startswith('blobs/') and len(data)>5000: data=b'x'+data[1:]
                files.append((item.name,data))
        p=self.write('tampered.tar',tar_archive(files))
        with self.assertRaisesRegex(ValueError,'SHA-256 mismatch'): self.db.check(p,'uno')
    def test_saved_image_missing_config_returns_json_error(self):
        p=self.write('missing_config.tar',tar_archive([('manifest.json',b'[{"Layers":["one.tar"]}]')]))
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf): code=main([str(p),'--game','uno','--db',str(self.db.path)])
        self.assertEqual(code,2); self.assertEqual(json.loads(buf.getvalue())['status'],'error')
    def test_saved_image_directory_symlink_root_resolved(self):
        link=tarfile.TarInfo('app'); link.type=tarfile.SYMTYPE; link.linkname='/opt/agent'
        p=self.write('dirlink.tar',saved_image([tar_archive([('app',link),('opt/agent/model.safetensors',self.original.read_bytes())])]))
        report=self.db.check(p,'uno')
        self.assertIn('exact_bytes',{m['method'] for m in report['matches']})
        self.assertEqual(report['docker_context']['selected_roots'],['/opt/agent'])
    def test_saved_image_selected_file_size_limit(self):
        p=self.write('limit.tar',saved_image([tar_archive([('app/model.safetensors',self.original.read_bytes())])]))
        with mock.patch('chroma_guard.images.MAX_FILE',1024):
            with self.assertRaisesRegex(ValueError,'selected image file'): self.db.check(p,'uno')
    def test_saved_image_parent_archive_compression(self):
        import gzip
        raw=saved_image([tar_archive([('app/model.safetensors',self.original.read_bytes())])])
        p=self.write('image.tar.gz',gzip.compress(raw))
        self.assertIn('exact_bytes',self.methods(p))
    def test_saved_image_no_image_root_escape(self):
        p=self.write('roots.tar',saved_image([tar_archive([('app/model.safetensors',self.original.read_bytes())])]))
        with self.assertRaisesRegex(ValueError,'absolute container path'): self.db.check(p,'uno',image_roots=['/../host'])
    def test_saved_image_removed_directory_has_no_deleted_policy_matches(self):
        lower=tar_archive([('app/models/policy.safetensors',self.original.read_bytes())])
        upper=tar_archive([('app/.wh.models',b''),('app/fresh.py',policy_source('new'))])
        p=self.write('remove_dir.tar',saved_image([lower,upper]))
        self.assertFalse(self.db.check(p,'uno')['matches'])
    def test_saved_image_full_root_scope_reports_uninspected_files(self):
        p=self.write('scope.tar',saved_image([tar_archive([('opt/model.safetensors',self.original.read_bytes()),('app/readme.txt',b'placeholder')])]))
        narrow=self.db.check(p,'uno')
        self.assertGreater(narrow['docker_context']['uninspected_regular_files'],0)
        full=self.db.check(p,'uno',image_roots=['/'])
        self.assertIn('exact_bytes',{m['method'] for m in full['matches']})
        self.assertEqual(full['docker_context']['uninspected_regular_files'],0)
    def test_download_rejects_private_host(self):
        for url in ['http://huggingface.co/model','https://127.0.0.1/model','https://example.com/model','file:///model']:
            with self.assertRaises(ValueError): download(url,'0'*64,self.root/'cache')
    def test_download_cache_validates_hash(self):
        data=b'verified content'; sha=hashlib.sha256(data).hexdigest(); cache=self.root/'cache'; cache.mkdir(); (cache/(sha+'.download')).write_bytes(data)
        with mock.patch('urllib.request.build_opener',side_effect=AssertionError('offline cache must not call network')):
            self.assertEqual(download('https://raw.githubusercontent.com/owner/repo/ref/file',sha,cache),data)
    def test_sync_cached_pinned_manifest(self):
        data=archive([('repo-ref/agent.safetensors',self.original.read_bytes())]); sha=hashlib.sha256(data).hexdigest()
        cache=self.root/'cache'; cache.mkdir(); (cache/(sha+'.download')).write_bytes(data)
        source={'id':'acquired','game':'bluff','label':'acquired','acquisition':{'url':'https://codeload.github.com/owner/repo/legacy.zip/ref','sha256':sha,'archive':True},'assets':[{'path':'agent.safetensors','sha256':hashlib.sha256(self.original.read_bytes()).hexdigest()}]}
        manifest=self.write('manifest.json',json.dumps({'schema_version':1,'sources':[source]}).encode())
        result=sync(manifest,self.root/'synced.sqlite3',cache,workers=1)
        self.assertEqual(result['sources_completed'],1); self.assertFalse(result['failures'])
    def test_sync_hash_mismatch_not_indexed(self):
        data=archive([('repo-ref/agent.safetensors',self.original.read_bytes())]); sha=hashlib.sha256(data).hexdigest()
        cache=self.root/'cache'; cache.mkdir(); (cache/(sha+'.download')).write_bytes(data)
        source={'id':'bad','game':'uno','label':'bad','acquisition':{'url':'https://codeload.github.com/a/b/legacy.zip/ref','sha256':sha,'archive':True},'assets':[{'path':'agent.safetensors','sha256':'0'*64}]}
        manifest=self.write('manifest.json',json.dumps({'schema_version':1,'sources':[source]}).encode())
        result=sync(manifest,self.root/'bad.sqlite3',cache,workers=1)
        self.assertEqual(result['sources_completed'],0); self.assertEqual(len(result['failures']),1)

class FormatTests(unittest.TestCase):
    def test_numeric_csv_repacking_matches_npy_tensor_values(self):
        arr=np.random.default_rng(55).normal(size=(16,32)).astype('<f8')
        text=io.StringIO(); np.savetxt(text,arr,delimiter=',',fmt='%.17g')
        raw=io.BytesIO(); np.save(raw,arr,allow_pickle=False)
        a=fingerprint(text.getvalue().encode(),'policy.csv'); b=fingerprint(raw.getvalue(),'policy.npy')
        self.assertTrue(a.complete); self.assertEqual(a.canonical,b.canonical)
    def test_numeric_csv_invalid_input_is_incomplete(self):
        for raw in [b'1,2\n3\n',b'weight,name\n1,abc\n',b'nan,inf\n',b'1,2\n#3,4\n']:
            self.assertFalse(fingerprint(raw,'policy.csv').complete)
    def test_numeric_csv_size_bound(self):
        fp=fingerprint(b'1,'*(8*1024*1024+1),'policy.csv')
        self.assertFalse(fp.complete); self.assertTrue(any('16 MiB' in issue for issue in fp.issues))
    def test_cheat_json_policy_repacking_ignores_generation_and_format(self):
        def head(n): return {'in':n,'hidden':16,'w':np.random.default_rng(n).normal(size=n*16+16+16+1).tolist()}
        obj={'gen':20,'play':head(8),'accuse':head(9)}
        a=fingerprint(json.dumps(obj).encode(),'policy.json'); obj['gen']=999
        b=fingerprint(json.dumps(obj,sort_keys=True,indent=2).encode(),'new.json')
        self.assertTrue(a.complete and b.complete); self.assertEqual(a.canonical,b.canonical)
        self.assertNotEqual(a.sha256,b.sha256)
    def test_cheat_json_policy_bad_dimensions_or_values_rejected(self):
        head={'in':8,'hidden':16,'w':[0.0]*161}
        for bad in [{**head,'in':10**12},{**head,'w':[float('nan')]*161},{**head,'w':[True]*161},{**head,'w':[0.0]*162}]:
            self.assertFalse(fingerprint(json.dumps({'play':bad,'accuse':head}).encode(),'policy.json').complete)
    def test_generic_json_not_misclassified_as_weights(self):
        fp=fingerprint(b'{"game":"triad-uno-v1","models":[]}','submission.json')
        self.assertEqual(fp.kind,'binary'); self.assertIsNone(fp.canonical)
    def test_cheat_json_duplicate_keys_rejected(self):
        raw=b'{"play":{"in":8,"in":9,"hidden":16,"w":[]},"accuse":{}}'
        fp=fingerprint(raw,'policy.json')
        self.assertFalse(fp.complete); self.assertTrue(any('duplicate' in issue for issue in fp.issues))
    def test_flax_msgpack_renamed_repacked_numeric_weights(self):
        import msgpack
        arr=np.random.default_rng(21).normal(size=(16,32)).astype('f4')
        ext=msgpack.ExtType(1,msgpack.packb([list(arr.shape),arr.dtype.name,arr.tobytes()],use_bin_type=True))
        a=fingerprint(msgpack.packb({'params':{'kernel':ext},'step':1},use_bin_type=True),'a.msgpack')
        b=fingerprint(msgpack.packb({'newname':ext,'step':123},use_bin_type=True),'b.msgpack')
        self.assertTrue(a.complete and b.complete); self.assertNotEqual(a.sha256,b.sha256)
        self.assertEqual(a.canonical,b.canonical)
    def test_flax_msgpack_near_weight_evidence(self):
        import msgpack
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); db=Database(root/'ref.sqlite3',write=True)
            def checkpoint(arr):
                ext=msgpack.ExtType(1,msgpack.packb([list(arr.shape),'float32',arr.tobytes()],use_bin_type=True))
                return msgpack.packb({'params':{'weight':ext}},use_bin_type=True)
            arr=np.random.default_rng(31).normal(size=(16,32)).astype('f4')
            a=root/'a.msgpack'; a.write_bytes(checkpoint(arr)); b=root/'b.msgpack'; b.write_bytes(checkpoint(arr+np.float32(1e-4)))
            try:
                db.add(scan(a),{'id':'flax','game':'bluff','label':'Flax'})
                self.assertIn('sampled_weight_similarity',{m['method'] for m in db.check(b,'bluff')['matches']})
            finally: db.close()
    def test_flax_msgpack_unknown_extension_rejected(self):
        import msgpack
        fp=fingerprint(msgpack.packb({'x':msgpack.ExtType(99,b'custom object')}),'bad.msgpack')
        self.assertFalse(fp.complete); self.assertTrue(any('unsupported' in w for w in fp.issues))
    def test_flax_msgpack_false_shape_rejected(self):
        import msgpack
        ext=msgpack.ExtType(1,msgpack.packb([[10**12],'float32',b'0'*32],use_bin_type=True))
        fp=fingerprint(msgpack.packb({'x':ext}),'bad.msgpack')
        self.assertFalse(fp.complete); self.assertTrue(fp.issues)
    def test_flax_msgpack_object_dtype_rejected(self):
        import msgpack
        ext=msgpack.ExtType(1,msgpack.packb([[1],'object',b'0'*8],use_bin_type=True))
        fp=fingerprint(msgpack.packb({'x':ext}),'bad.msgpack')
        self.assertFalse(fp.complete); self.assertTrue(any('unsafe' in w for w in fp.issues))
    def test_flax_msgpack_duplicate_mapping_rejected(self):
        import msgpack
        raw=b'\x82'+msgpack.packb('x')+msgpack.packb(1)+msgpack.packb('x')+msgpack.packb(2)
        fp=fingerprint(raw,'bad.msgpack')
        self.assertFalse(fp.complete); self.assertTrue(any('duplicate' in w for w in fp.issues))
    def test_hdf5_external_link_not_silently_ignored(self):
        import h5py
        buf=io.BytesIO()
        with h5py.File(buf,'w') as h:
            h.create_dataset('valid',data=np.ones(512,dtype='f4'))
            h['outside']=h5py.ExternalLink('private.h5','/weights')
        fp=fingerprint(buf.getvalue(),'bad.h5')
        self.assertFalse(fp.complete); self.assertTrue(any('links rejected' in w for w in fp.issues))
    def test_hdf5_metadata_change(self):
        import h5py
        arr=np.random.default_rng(18).normal(size=(16,32)).astype('f4'); results=[]
        for name in ['old','renamed']:
            buf=io.BytesIO()
            with h5py.File(buf,'w') as h:
                h.create_dataset(name,data=arr); h.attrs['metadata']=name
            results.append(fingerprint(buf.getvalue(),'model.h5'))
        self.assertTrue(all(x.complete for x in results)); self.assertEqual(results[0].canonical,results[1].canonical)
    def test_hdf5_external_dataset_rejected(self):
        import h5py
        buf=io.BytesIO()
        with h5py.File(buf,'w') as h: h.create_dataset('external',shape=(100,),dtype='f4',external=[('private.data',0,400)])
        self.assertTrue(fingerprint(buf.getvalue(),'bad.h5').issues)
    def test_onnx_initializer_hash(self):
        import onnx
        from onnx import helper,numpy_helper
        arr=np.random.default_rng(3).normal(size=(16,32)).astype('f4')
        values=[]
        for name in ['original','renamed']:
            graph=helper.make_graph([],name,[],[],initializer=[numpy_helper.from_array(arr,name)])
            model=helper.make_model(graph)
            values.append(fingerprint(model.SerializeToString(),'model.onnx'))
        self.assertTrue(all(x.complete for x in values)); self.assertEqual(values[0].canonical,values[1].canonical)
    def test_onnx_external_rejected(self):
        import onnx
        from onnx import helper
        tensor=onnx.TensorProto(); tensor.name='p'; tensor.data_type=onnx.TensorProto.FLOAT; tensor.dims.extend([256])
        tensor.data_location=onnx.TensorProto.EXTERNAL
        kv=tensor.external_data.add(); kv.key='location'; kv.value='private.bin'
        graph=helper.make_graph([],'external',[],[],initializer=[tensor])
        self.assertTrue(fingerprint(helper.make_model(graph).SerializeToString(),'bad.onnx').issues)

if __name__=='__main__': unittest.main()
