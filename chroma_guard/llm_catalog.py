"""Explicit, pinned public LLM reference acquisition. Never used by local checks."""
import concurrent.futures,hashlib,json,re,threading,time,urllib.parse,urllib.request
from pathlib import Path,PurePosixPath
from .fingerprints import Fingerprint,digest
from .llm import LLMBudget,llm_file,MAX_LLM_FILE,safe_header,prefix_fingerprint,lora_geometry,lora_block_fingerprint,DTYPES,_numpy
import io,struct

PUBLIC_HOSTS={'huggingface.co','raw.githubusercontent.com','cdn-lfs.huggingface.co','cdn-lfs.hf.co','cdn-lfs-us-1.hf.co','cas-bridge.xethub.hf.co','transfer.xethub.hf.co','us.aws.cdn.hf.co'}

def validate_url(url):
    p=urllib.parse.urlparse(url)
    if p.scheme!='https' or p.hostname not in PUBLIC_HOSTS or p.username or p.password or p.port not in (None,443):raise ValueError('LLM URL must use an approved public HTTPS host')

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while raw:=f.read(4*1024**2):h.update(raw)
    return h.hexdigest()

def sample_reference(row,cache=None):
    """Read immutable safetensors metadata plus eight distributed tensor prefixes."""
    cache_path=None
    if cache is not None:
        key=digest(json.dumps(['llm-prefix-v2',row['id'],row['revision'],row['weight_path'],row['size_bytes'],row.get('host_reported_sha256')],separators=(',',':')).encode())
        cache_path=Path(cache)/(key+'.sample.json')
        if cache_path.is_symlink():raise ValueError('sample cache symlink rejected')
        if cache_path.is_file():
            saved=json.loads(cache_path.read_text(encoding='utf8'))
            if saved.get('algorithm')=='llm-prefix-v2' and saved.get('size')==row['size_bytes'] and (not row.get('host_reported_sha256') or saved.get('sha256')==row['host_reported_sha256']):
                features=saved.get('features',{})
                if len(features.get('llm_prefix',[]))>=4 and all(re.fullmatch('[0-9a-f]{64}',h) for hs in features.values() for h in hs):return Fingerprint(row['weight_path'],saved['sha256'],row['size_bytes'],kind=saved['kind'],features=features)
    class Redirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,req,fp,code,msg,headers,newurl):validate_url(newurl);return super().redirect_request(req,fp,code,msg,headers,newurl)
    opener=urllib.request.build_opener(Redirect);target=[row['download_url']]
    def read_range(start,end):
        req=urllib.request.Request(target[0],headers={'User-Agent':'CHROMA-Guard/1.5','Range':f'bytes={start}-{end}'})
        with opener.open(req,timeout=30) as response:
            validate_url(response.geturl());target[0]=response.geturl()
            if response.status==206:
                if response.headers.get('Content-Range')!=f"bytes {start}-{end}/{row['size_bytes']}":raise ValueError('sample response range mismatch')
                raw=response.read(end-start+1)
            elif response.status==200:
                # Small reads from servers that ignore range are bounded; do not download a large prefix.
                if end>=1024**2:raise ValueError('sample host must honor ranges beyond 1 MiB')
                raw=response.read(end+1)[start:]
            else:raise ValueError('unexpected sample response')
        if len(raw)!=end-start+1:raise ValueError('truncated reference sample')
        return raw
    first=read_range(0,7);n=struct.unpack('<Q',first)[0]
    if not 2<=n<=16*1024**2:raise ValueError('invalid reference header length')
    records=safe_header(io.BytesIO(first+read_range(8,7+n)),row['size_bytes']);np=_numpy()
    candidates=[r for r in records if r['dtype']=='BF16' or np.dtype(r['dtype']).kind=='f']
    # Inspect up to sixteen evenly distributed tensors, retaining at most eight informative samples.
    indexes=np.linspace(0,len(candidates)-1,min(16,len(candidates)),dtype=np.int64) if candidates else []
    hashes=[];blocks=[]
    for i in indexes:
        r=candidates[int(i)];unit=2 if r['dtype']=='BF16' else np.dtype(r['dtype']).itemsize;g=lora_geometry(r);length=min(r['size'],max(256,g[2] if g else 0)*unit)
        if length<128*unit:continue
        raw=read_range(r['offset'],r['offset']+length-1);h=prefix_fingerprint(r,raw)
        block=lora_block_fingerprint(r,raw)
        if h and h not in hashes:hashes.append(h)
        if block and block not in blocks:blocks.append(block)
        if len(hashes)>=8:break
    if len(hashes)<4:raise ValueError('fewer than four informative reference tensor prefixes')
    sha=row.get('host_reported_sha256')
    if not sha:sha=digest(b'CHROMA-SAMPLED-REFERENCE\0'+json.dumps([row['id'],row['revision'],row['weight_path'],sorted(hashes)],separators=(',',':')).encode())
    fp=Fingerprint(row['weight_path'],sha,row['size_bytes'],kind='weights' if row.get('host_reported_sha256') else 'llm_sample_reference',features={'llm_prefix':hashes,'llm_lora_block':blocks})
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True,exist_ok=True);tmp=cache_path.with_suffix('.json.'+str(threading.get_ident())+'.tmp')
        if tmp.is_symlink():raise ValueError('sample cache temporary symlink rejected')
        tmp.write_text(json.dumps({'algorithm':'llm-prefix-v2','sha256':sha,'size':row['size_bytes'],'kind':fp.kind,'features':fp.features},indent=2)+'\n',encoding='utf8');tmp.replace(cache_path)
    return fp

def download(row,cache):
    validate_url(row['download_url']);size=row['size_bytes'];expected=row['host_reported_sha256']
    target=Path(cache)/(expected+'.weights');target.parent.mkdir(parents=True,exist_ok=True)
    if target.is_symlink():raise ValueError('LLM cache symlink rejected')
    if target.is_file() and target.stat().st_size==size and file_hash(target)==expected:return target
    class PublicRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,req,fp,code,msg,headers,newurl):
            validate_url(newurl);return super().redirect_request(req,fp,code,msg,headers,newurl)
    opener=urllib.request.build_opener(PublicRedirect);tmp=target.with_name(target.name+'.'+str(threading.get_ident())+'.tmp')
    if tmp.is_symlink():raise ValueError('LLM cache temporary symlink rejected')
    try:
        h=hashlib.sha256();total=0;started=time.monotonic()
        with tmp.open('wb') as output:
            # Bounded ranges avoid hanging whole-object transfers and enforce server offsets.
            while total<size:
                end=min(size-1,total+256*1024-1)
                request=urllib.request.Request(row['download_url'],headers={'User-Agent':'CHROMA-Guard/1.5','Range':f'bytes={total}-{end}'})
                with opener.open(request,timeout=45) as response:
                    if response.status==206:
                        if response.headers.get('Content-Range')!=f'bytes {total}-{end}/{size}':raise ValueError('LLM content range differs from requested pinned range')
                    elif response.status!=200 or total!=0 or size>256*1024:raise ValueError('LLM host did not honor bounded range')
                    raw=response.read(end-total+1)
                if len(raw)!=end-total+1:raise ValueError('truncated/oversized LLM range')
                h.update(raw);output.write(raw);total+=len(raw)
                if time.monotonic()-started>900:raise ValueError('LLM download exceeded 15-minute transfer limit')
        if total!=size or h.hexdigest()!=expected:raise ValueError('LLM payload size/SHA-256 mismatch')
        tmp.replace(target);return target
    finally:
        if tmp.is_file():tmp.unlink()

def sync_llm(manifest,db_path,cache,workers=2,exact_only=False):
    from .database import Database
    if not 1<=workers<=4:raise ValueError('LLM workers must be between 1 and 4')
    obj=json.loads(Path(manifest).read_text(encoding='utf8'))
    if obj.get('schema_version')!=1 or not isinstance(obj.get('adapters'),list) or len(obj['adapters'])>10000:raise ValueError('invalid LLM catalog schema/entry count')
    rows=obj['adapters'];seen=set()
    for r in rows:
        sha=r.get('host_reported_sha256','');revision=r.get('revision','');size=r.get('size_bytes');path=r.get('weight_path','')
        if not sha:
            if not re.fullmatch('[0-9a-f]{40}',r.get('git_blob_oid','')):raise ValueError('Unhashed reference requires pinned Git blob identity')
        elif not isinstance(sha,str) or not re.fullmatch('[0-9a-f]{64}',sha):raise ValueError('LLM reference requires pinned SHA-256')
        if not isinstance(revision,str) or not re.fullmatch('[0-9a-f]{40}',revision):raise ValueError('LLM reference requires immutable revision')
        if type(size) is not int or not 0<size<=MAX_LLM_FILE:raise ValueError('invalid LLM reference size')
        if not path or '\\' in path or PurePosixPath(path).is_absolute() or '..' in PurePosixPath(path).parts or ':' in path:raise ValueError('unsafe LLM reference path')
        validate_url(r['download_url'])
        if revision not in urllib.parse.unquote(urllib.parse.urlparse(r['download_url']).path).split('/'):raise ValueError('LLM download URL does not pin its revision')
        key=(r['id'],revision,path)
        if key in seen:raise ValueError('duplicate LLM reference artifact')
        seen.add(key)
    def source(r):
        return {'id':'llm:'+r['id']+'@'+r['revision'],'game':'llm','label':r['id'],'url':r['repository_url'],'license':r.get('license','unknown'),'category':'public_llm_reference','details':{'revision':r['revision'],'declared_base':r.get('source_base'),'rank':r.get('rank'),'task':r.get('task_note'),'research_category':r.get('category'),'license_basis':'Research metadata only; reuse permission not established','full_tensor_index_requested':bool(r.get('index_full_tensors'))}}
    db=Database(db_path,write=True);failures=[];full=0
    try:
        # Every curated file first gets an exact hash origin, even if enhanced acquisition fails.
        for r in rows:
            if r.get('host_reported_sha256'):
                src=source(r)
                obsolete=db.conn.execute("SELECT artifacts.id FROM artifacts JOIN origins ON origins.artifact_id=artifacts.id WHERE origins.source_id=? AND origins.path=? AND artifacts.kind='llm_sample_reference'",(src['id'],r['weight_path'])).fetchall()
                with db.conn:
                    for old in obsolete:
                        db.conn.execute('DELETE FROM origins WHERE artifact_id=? AND source_id=? AND path=?',(old[0],src['id'],r['weight_path']))
                        if not db.conn.execute('SELECT 1 FROM origins WHERE artifact_id=?',(old[0],)).fetchone():
                            db.conn.execute('DELETE FROM features WHERE artifact_id=?',(old[0],));db.conn.execute('DELETE FROM artifacts WHERE id=?',(old[0],))
                db.add([Fingerprint(r['weight_path'],r['host_reported_sha256'],r['size_bytes'],kind='weights')],src)
        selected=[] if exact_only else rows
        def prepare(r):
            try:
                if r.get('index_full_tensors') and r.get('host_reported_sha256'):
                    path=download(r,cache);fp=llm_file(path,r['weight_path'],LLMBudget())[0]
                    if not fp.complete:raise ValueError('; '.join(fp.issues))
                else:fp=sample_reference(r,cache)
                return r,fp,None
            except (OSError,ValueError) as e:return r,None,str(e)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for r,fp,error in pool.map(prepare,selected):
                if error:failures.append({'id':r['id'],'path':r['weight_path'],'error':error});continue
                db.add([fp],source(r));full+=int(fp.complete)
        return {'status':'synced' if not failures else 'partial','llm_file_origins_indexed':len(rows),'full_tensor_origins_indexed_this_run':full,'exact_only_requested':exact_only,'failures':failures,'coverage':db.llm_coverage(),'database':db.stats()}
    finally:db.close()
