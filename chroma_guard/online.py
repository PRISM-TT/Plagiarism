"""Explicit bounded Hugging Face discovery. No submission bytes/hashes are sent."""
import json,re,urllib.parse,urllib.request
from datetime import datetime,timezone
from pathlib import Path,PurePosixPath
from .fingerprints import Fingerprint,Budget
from .llm_catalog import validate_url,download,sample_reference
from .database import Database

REPO=re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*')
SUFFIXES={'.safetensors','.gguf','.pt','.pth','.ckpt','.h5','.hdf5','.npy','.npz','.onnx','.msgpack','.bin','.weights'}

def public_json(url):
    validate_url(url)
    class Redirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,req,fp,code,msg,headers,newurl):
            validate_url(newurl);return super().redirect_request(req,fp,code,msg,headers,newurl)
    request=urllib.request.Request(url,headers={'User-Agent':'CHROMA-Guard-evidence/1.6'})
    with urllib.request.build_opener(Redirect).open(request,timeout=20) as response:
        validate_url(response.geturl());raw=response.read(4*1024**2+1)
    if len(raw)>4*1024**2:raise ValueError('public metadata response exceeds 4 MiB')
    return json.loads(raw)

def sync_hf(db_path,cache,searches=None,repositories=None,max_repos=50,samples=False,full_budget_mb=0):
    if not 1<=max_repos<=500:raise ValueError('online repository limit must be 1..500')
    if not 0<=full_budget_mb<=1024:raise ValueError('online full-download budget must be 0..1024 MiB')
    searches=['chess','uno','bluff','cheat'] if searches is None else searches
    if len(searches)>16 or any(not isinstance(q,str) or not 1<=len(q)<=128 for q in searches):raise ValueError('invalid online search count/length')
    ids=[];failures=[];seen=set();fetched=datetime.now(timezone.utc).isoformat()
    def add(repo):
        if not isinstance(repo,str) or not REPO.fullmatch(repo):raise ValueError('invalid Hugging Face repository identity')
        if repo not in seen and len(ids)<max_repos:seen.add(repo);ids.append(repo)
    for repo in repositories or []:add(repo)
    for query in searches:
        if len(ids)>=max_repos:break
        url='https://huggingface.co/api/models?'+urllib.parse.urlencode({'search':query,'limit':min(100,max_repos-len(ids)),'sort':'downloads','direction':-1})
        try:
            rows=public_json(url)
            if not isinstance(rows,list):raise ValueError('model discovery response is not an array')
            for row in rows:
                if isinstance(row,dict):add(row.get('id'))
        except (OSError,ValueError,TypeError) as error:failures.append({'search':query,'error':str(error)})
    db=Database(db_path,write=True);files=enhanced=full=0;spent=0
    try:
        for repo in ids:
            try:
                info=public_json('https://huggingface.co/api/models/'+repo+'?blobs=true')
                revision=info.get('sha') if isinstance(info,dict) else None
                if not isinstance(revision,str) or not re.fullmatch('[0-9a-f]{40}',revision):raise ValueError('public model has no immutable commit identity')
                siblings=info.get('siblings',[])
                if not isinstance(siblings,list) or len(siblings)>10000:raise ValueError('invalid/excessive repository file list')
                config=None
                if any(isinstance(s,dict) and s.get('rfilename')=='adapter_config.json' for s in siblings):
                    try:config=public_json(f'https://huggingface.co/{repo}/resolve/{revision}/adapter_config.json')
                    except (OSError,ValueError) as error:failures.append({'repo':repo,'stage':'adapter_metadata','error':str(error)})
                selected_config={k:config[k] for k in ('peft_type','base_model_name_or_path','r','lora_alpha','lora_dropout','fan_in_fan_out','use_rslora','use_dora','target_modules','modules_to_save','rank_pattern','alpha_pattern') if isinstance(config,dict) and k in config}
                if len(json.dumps(selected_config))>65536:selected_config={'metadata_omitted':'selected adapter config exceeds 64 KiB'}
                source={'id':'hf-online:'+repo+'@'+revision,'game':'llm','label':repo,'url':'https://huggingface.co/'+repo,'license':'unknown','category':'public_llm_reference',
                        'details':{'revision':revision,'metadata_fetched_at_utc':fetched,'hash_basis':'Hugging Face hosting metadata; full acquisition is independently checked when recorded','independently_verified_sha256s':[],'adapter_config':selected_config or None,'policy_permission':'not established'}}
                for sibling in siblings:
                    if not isinstance(sibling,dict):continue
                    path=sibling.get('rfilename','');lfs=sibling.get('lfs') or {}
                    if not isinstance(lfs,dict):raise ValueError('invalid public LFS metadata')
                    sha=lfs.get('sha256');size=sibling.get('size',lfs.get('size'))
                    if not isinstance(path,str) or PurePosixPath(path).suffix.lower() not in SUFFIXES:continue
                    if not path or '\\' in path or ':' in path or PurePosixPath(path).is_absolute() or '..' in PurePosixPath(path).parts:raise ValueError('unsafe public model path')
                    if not isinstance(sha,str) or not re.fullmatch('[0-9a-f]{64}',sha) or type(size) is not int or not 0<size<=8*1024**3:continue
                    db.add([Fingerprint(path,sha,size,kind='weights')],source);files+=1
                    row={'id':repo,'revision':revision,'weight_path':path,'size_bytes':size,'host_reported_sha256':sha,'download_url':f'https://huggingface.co/{repo}/resolve/{revision}/'+urllib.parse.quote(path,safe='/')}
                    try:
                        if size<=512*1024**2 and spent+size<=full_budget_mb*1024**2:
                            spent+=size;local=download(row,cache)
                            if path.lower().endswith(('.safetensors','.gguf')):
                                from .llm import llm_file,LLMBudget
                                fingerprints=llm_file(local,path,LLMBudget())
                            else:
                                from .weights import model_fingerprints
                                fingerprints=model_fingerprints(local.read_bytes(),path,Budget())
                            source['details']['independently_verified_sha256s'].append(sha);db.add(fingerprints,source);full+=1
                        elif samples and path.lower().endswith('.safetensors'):
                            db.add([sample_reference(row,cache)],source);enhanced+=1
                    except (OSError,ValueError,KeyError,TypeError) as error:failures.append({'repo':repo,'path':path,'stage':'enhancement','error':str(error)})
            except (OSError,ValueError,KeyError,TypeError) as error:failures.append({'repo':repo,'error':str(error)})
        return {'status':'partial' if failures else 'synced','provider':'Hugging Face public repository metadata','fetched_at_utc':fetched,
                'repositories_inspected':len(ids),'weight_file_origins_indexed':files,'sampled_files_enhanced':enhanced,'full_payloads_acquired':full,'full_download_bytes_attempted':spent,
                'searches':searches,'repository_limit':max_repos,'exhaustive':False,'participant_uploads':False,'participant_hash_queries':False,
                'failures':failures,'database':db.stats(),'limitations':['Bounded repository discovery, not a global reverse-hash API','Unindexed, private, gated and historical artifacts may be absent','Metadata-only hashes do not detect changed/repacked weights; sampled references are limited']}
    finally:db.close()
