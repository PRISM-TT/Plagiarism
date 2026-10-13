"""URL + immutable SHA and organizer source TAR intake regressions."""
import contextlib,hashlib,io,json,tarfile,tempfile,unittest
from pathlib import Path
from unittest import mock
from test_checker import archive,tar_archive,safetensors,policy_source,saved_image
import numpy as np
from chroma_guard.cli import main
from chroma_guard.database import Database
from chroma_guard.fingerprints import scan
from chroma_guard.repository import repository_identity,fetch_public_repository

class RepositoryFormatTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.db=Database(self.root/'ref.sqlite3',write=True)
        self.weights=safetensors({'policy':np.random.default_rng(173).normal(size=(32,32)).astype('<f4')})
        file=self.root/'reference.safetensors';file.write_bytes(self.weights)
        self.db.add(scan(file),{'id':'reference','game':'uno','label':'UNO test weights'})
        self.sha='a'*40
    def tearDown(self):self.db.close();self.temp.cleanup()
    def files(self,game='triad-uno-v1'):
        return [('submission.json',json.dumps({'game':game,'protocol_version':'1.0','entrypoint':['python','src/agent.py'],'execution':'cpu','language':'python','models':['weights/policy.safetensors']}).encode()),
                ('Dockerfile',b'FROM python:3.12\nCOPY . /app\nRUN touch SHOULD_NOT_EXECUTE\n'),
                ('src/agent.py',policy_source()),('requirements.txt',b'numpy==2.1.3\n'),
                ('README.md',b'Test UNO source submission\n'),('provenance.md',b'Synthetic test policy and dataset\n'),('weights/policy.safetensors',self.weights)]
    def write_tar(self,name='team.tar',wrapper='',gzip=False,files=None):
        file=self.root/name;file.write_bytes(tar_archive([(wrapper+p,v) for p,v in (files or self.files())],gzip));return file
    def test_root_source_tar_finds_declared_weights_and_never_builds(self):
        report=self.db.check(self.write_tar(),'uno')
        self.assertEqual(report['status'],'review_required');self.assertEqual(report['source_archive']['format'],'source_tar')
        self.assertEqual(report['sdk_contract']['declared_models'],['weights/policy.safetensors'])
        self.assertFalse(report['docker_context']['build_executed']);self.assertFalse((self.root/'SHOULD_NOT_EXECUTE').exists())
    def test_wrapped_source_tar_supported(self):
        report=self.db.check(self.write_tar(wrapper='team-checkout/'),'uno')
        self.assertEqual(report['status'],'review_required');self.assertEqual(report['source_archive']['root'],'team-checkout')
    def test_gzip_source_tar_supported(self):
        self.assertEqual(self.db.check(self.write_tar('team.tar.gz',gzip=True),'uno')['status'],'review_required')
    def test_source_tar_mismatched_game_rejected(self):
        with self.assertRaisesRegex(ValueError,'differs'):self.db.check(self.write_tar(files=self.files('triad-bluff-v1')),'uno')
    def test_source_tar_traversal_rejected(self):
        with self.assertRaisesRegex(ValueError,'unsafe'):self.db.check(self.write_tar(files=self.files()+[('../outside.py',b'pass')]),'uno')
    def test_source_tar_links_rejected(self):
        link=tarfile.TarInfo('src/link.py');link.type=tarfile.SYMTYPE;link.linkname='/host/secret'
        with self.assertRaisesRegex(ValueError,'links'):self.db.check(self.write_tar(files=self.files()+[('src/link.py',link)]),'uno')
    def test_source_tar_duplicate_rejected(self):
        with self.assertRaisesRegex(ValueError,'duplicate'):self.db.check(self.write_tar(files=self.files()+[('submission.json',b'{}')]),'uno')
    def test_source_tar_git_metadata_not_inspected(self):
        report=self.db.check(self.write_tar(files=self.files()+[('.git/private-object',self.weights)]),'uno')
        self.assertEqual(report['source_archive']['git_metadata_entries_ignored'],1)
        self.assertFalse(any('.git/' in m['submitted_path'] for m in report['matches']))
    def test_directory_git_metadata_not_inspected(self):
        folder=self.root/'checkout';folder.mkdir();(folder/'agent.py').write_bytes(policy_source())
        (folder/'.git').mkdir();(folder/'.git/object').write_bytes(self.weights)
        self.assertFalse(self.db.check(folder,'uno')['matches'])
    def test_source_tar_explicit_image_root_rejected(self):
        with self.assertRaisesRegex(ValueError,'not applicable'):self.db.check(self.write_tar(),'uno',image_roots=['/app'])
    def test_source_tar_cross_team_add_uses_source_files(self):
        target=self.root/'local.sqlite3';stdout=io.StringIO()
        with contextlib.redirect_stdout(stdout):code=main(['add',str(self.write_tar()),'--game','uno','--id','team','--label','Team','--db',str(target)])
        self.assertEqual(code,0);self.assertEqual(json.loads(stdout.getvalue())['docker_context']['format'],'source_tar')
        local=Database(target)
        try:self.assertEqual(local.check(self.write_tar(),'uno')['status'],'review_required')
        finally:local.close()
    def test_saved_image_still_uses_layer_reader(self):
        file=self.root/'image.tar';file.write_bytes(saved_image([tar_archive([('app/weights/model.safetensors',self.weights)])]))
        report=self.db.check(file,'uno');self.assertEqual(report['status'],'review_required');self.assertIsNone(report['source_archive'])
        self.assertEqual(report['docker_context']['inspection'],'saved_image_final_filesystem')
    def test_full_sha_and_dot_git_normalized(self):
        self.assertEqual(repository_identity('https://github.com/team/agent.git',self.sha.upper()),('team','agent',self.sha))
    def test_branches_and_abbreviated_sha_rejected(self):
        for sha in ['main','a'*7,'a'*39,'a'*41,'z'*40]:
            with self.subTest(sha=sha),self.assertRaises(ValueError):repository_identity('https://github.com/team/agent',sha)
    def test_non_github_credentials_and_extra_paths_rejected(self):
        for url in ['http://github.com/team/agent','https://example.com/team/agent','https://token@github.com/team/agent','https://github.com/team/agent/tree/main','https://github.com/team/agent?token=secret','https://github.com/team/agent#main','https://github.com:444/team/agent']:
            with self.subTest(url=url),self.assertRaises(ValueError):repository_identity(url,self.sha)
    def opener(self,metadata,payload):
        class Response(io.BytesIO):headers={}
        opener=mock.Mock();opener.open.side_effect=[Response(json.dumps(metadata).encode()),Response(payload)];return opener
    def test_remote_full_commit_verified_and_archive_hash_recorded(self):
        payload=archive([('checkout/'+p,v) for p,v in self.files()])
        with mock.patch('chroma_guard.repository.urllib.request.build_opener',return_value=self.opener({'sha':self.sha},payload)):
            path,identity=fetch_public_repository('https://github.com/team/agent',self.sha,self.root)
        self.assertTrue(identity['commit_verified']);self.assertEqual(identity['archive_sha256'],hashlib.sha256(payload).hexdigest());self.assertEqual(path.read_bytes(),payload)
    def test_remote_resolved_commit_mismatch_rejected(self):
        with mock.patch('chroma_guard.repository.urllib.request.build_opener',return_value=self.opener({'sha':'b'*40},b'')):
            with self.assertRaisesRegex(ValueError,'does not equal'):fetch_public_repository('https://github.com/team/agent',self.sha,self.root)
    def test_remote_nonzip_download_rejected(self):
        with mock.patch('chroma_guard.repository.urllib.request.build_opener',return_value=self.opener({'sha':self.sha},b'not a ZIP')):
            with self.assertRaisesRegex(ValueError,'not a ZIP'):fetch_public_repository('https://github.com/team/agent',self.sha,self.root)
    def test_remote_download_size_limit_rejected(self):
        payload=archive([('checkout/'+p,v) for p,v in self.files()])
        with mock.patch('chroma_guard.repository.urllib.request.build_opener',return_value=self.opener({'sha':self.sha},payload)),mock.patch('chroma_guard.repository.MAX_FILE',8):
            with self.assertRaisesRegex(ValueError,'512 MiB'):fetch_public_repository('https://github.com/team/agent',self.sha,self.root)
    def test_remote_cli_returns_json_reuse_evidence_and_identity(self):
        payload=archive([('checkout/'+p,v) for p,v in self.files()]);stdout=io.StringIO()
        with mock.patch('chroma_guard.repository.urllib.request.build_opener',return_value=self.opener({'sha':self.sha},payload)),contextlib.redirect_stdout(stdout):
            code=main(['check-repo','https://github.com/team/agent','--commit',self.sha,'--game','uno','--db',str(self.db.path)])
        report=json.loads(stdout.getvalue());self.assertEqual(code,10);self.assertTrue(report['repository_capture']['commit_verified'])
        self.assertEqual(report['submission'],'https://github.com/team/agent@'+self.sha);self.assertEqual(report['sdk_contract']['game'],'triad-uno-v1')
