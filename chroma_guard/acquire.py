"""Explicit online acquisition. Checking submissions never calls these functions."""
import concurrent.futures, hashlib, io, json, os, time, urllib.error, urllib.parse, urllib.request, zipfile
from datetime import datetime,timezone
from pathlib import Path
from .database import Database
from .fingerprints import Budget,scan_bytes

HOSTS={'codeload.github.com','raw.githubusercontent.com','huggingface.co'}
MAX_DOWNLOAD=128*1024*1024
FOSS={'MIT','Apache-2.0','BSD-2-Clause','BSD-3-Clause','GPL-2.0','GPL-3.0','AGPL-3.0','LGPL-2.1','LGPL-3.0','MPL-2.0','ISC','Unlicense','CC0-1.0'}

def download(url,expected_sha,cache):
    parsed=urllib.parse.urlparse(url)
    if parsed.scheme!='https' or parsed.hostname not in HOSTS or parsed.username or parsed.password:
        raise ValueError('download URL must use HTTPS on an approved public source host')
    if len(expected_sha)!=64 or any(c not in '0123456789abcdef' for c in expected_sha):
        raise ValueError('acquisition requires a pinned SHA-256')
    cache=Path(cache); cache.mkdir(parents=True,exist_ok=True)
    target=cache/(expected_sha+'.download')
    if target.exists():
        data=target.read_bytes()
        if len(data)<=MAX_DOWNLOAD and hashlib.sha256(data).hexdigest()==expected_sha: return data
    # Reject redirects outside the public hosting services (HF CDN downloads excluded).
    class PublicRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,req,fp,code,msg,headers,newurl):
            p=urllib.parse.urlparse(newurl)
            if p.scheme!='https' or p.hostname not in HOSTS: raise ValueError('unapproved download redirect')
            return super().redirect_request(req,fp,code,msg,headers,newurl)
    opener=urllib.request.build_opener(PublicRedirect)
    error=None
    for attempt in range(3):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'CHROMA-Guard/1.0'})
            with opener.open(req,timeout=45) as r:
                if int(r.headers.get('Content-Length','0'))>MAX_DOWNLOAD: raise ValueError('download size limit exceeded')
                data=r.read(MAX_DOWNLOAD+1)
            if len(data)>MAX_DOWNLOAD: raise ValueError('download size limit exceeded')
            if hashlib.sha256(data).hexdigest()!=expected_sha: raise ValueError('download SHA-256 mismatch')
            temp=target.with_name(target.name+'.'+str(os.getpid())+'.tmp')
            temp.write_bytes(data); temp.replace(target)
            return data
        except (urllib.error.URLError,TimeoutError) as e:
            error=e
            if attempt<2: time.sleep(2**attempt)
    raise ValueError('download failed: '+str(error))

def sync(manifest,db_path,cache,workers=4):
    if not 1<=workers<=8: raise ValueError('workers must be between 1 and 8')
    obj=json.loads(Path(manifest).read_text(encoding='utf8'))
    if obj.get('schema_version')!=1: raise ValueError('unsupported manifest schema')
    sources=obj['sources']
    def prepare(source):
        try:
            acq=source['acquisition']; raw=download(acq['url'],acq['sha256'],cache)
            fingerprints=[]; budget=Budget()
            if acq.get('archive'):
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    names=z.namelist()
                    if len(names)!=len(set(names)): raise ValueError('duplicate archive entries')
                    roots={n.split('/')[0] for n in names}
                    if len(roots)!=1: raise ValueError('archive must have one top-level directory')
                    root=next(iter(roots))
                    for asset in source['assets']:
                        path=asset['path']
                        if '..' in path.replace('\\','/').split('/') or path.startswith(('/','\\')):
                            raise ValueError('unsafe manifest path')
                        info=z.getinfo(root+'/'+path)
                        if info.file_size>512*1024*1024: raise ValueError('asset size limit exceeded')
                        data=z.read(info)
                        if hashlib.sha256(data).hexdigest()!=asset['sha256']: raise ValueError('asset SHA-256 mismatch: '+path)
                        fingerprints.extend(scan_bytes(data,path,budget))
            else:
                if len(source['assets'])!=1: raise ValueError('single-file source requires one asset')
                asset=source['assets'][0]
                if hashlib.sha256(raw).hexdigest()!=asset['sha256']: raise ValueError('asset SHA-256 mismatch')
                fingerprints=scan_bytes(raw,asset['path'],budget)
            return source,fingerprints,None
        except Exception as e: return source,[],str(e)
    db=Database(db_path,write=True); failures=[]; completed=0; artifacts=0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for source,fps,error in pool.map(prepare,sources):
                if error: failures.append({'source':source['id'],'error':error}); continue
                db.add(fps,source); completed+=1; artifacts+=len(fps)
        return {'status':'synced' if not failures else 'partial','sources_completed':completed,
                'artifacts_processed':artifacts,'failures':failures,'database':db.stats()}
    finally: db.close()

def discover(output):
    """Produce candidates, never automatically classify candidates as game models/FOSS."""
    queries=['uno reinforcement learning','uno DQN','uno PPO','uno neural network',
             'bluff card learning','cheat card learning','bullshit card learning',
             'dubito','dubito reinforcement learning','dubito machine learning','"I doubt it" card']
    repos={}; logs=[]
    headers={'User-Agent':'CHROMA-Guard/1.0','Accept':'application/vnd.github+json'}
    token=os.environ.get('GITHUB_TOKEN')
    if token: headers['Authorization']='Bearer '+token
    for query in queries:
        url='https://api.github.com/search/repositories?'+urllib.parse.urlencode({'q':query,'per_page':100})
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=30) as r: data=json.load(r)
            logs.append({'query':query,'total_count':data['total_count'],'retrieved':len(data['items']),'incomplete':data['incomplete_results']})
            for item in data['items']:
                repos[item['full_name']]={k:item.get(k) for k in ['full_name','html_url','description','license','default_branch','fork']}
        except Exception as e: logs.append({'query':query,'error':str(e)})
        time.sleep(7)
    hf={}
    for term in ['uno','bluff','bullshit','cheat']:
        try:
            with urllib.request.urlopen('https://huggingface.co/api/models?search='+term+'&full=true&limit=200',timeout=30) as r: hf[term]=json.load(r)
        except Exception as e: hf[term]={'error':str(e)}
    result={'retrieved_at':datetime.now(timezone.utc).isoformat(),'github_queries':logs,
            'github_candidates':list(repos.values()),'huggingface_candidates':hf,
            'note':'Manually verify gameplay relevance, ML evidence, license scope, and artifact hashes before indexing. Search caps apply; this is not an exhaustive list.'}
    path=Path(output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(result,indent=2),encoding='utf8')
    return {'status':'candidate_discovery_saved','output':str(path.resolve()),'github_candidates':len(repos),'query_errors':sum('error' in x for x in logs)}
