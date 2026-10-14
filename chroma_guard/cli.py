import argparse,json,sqlite3,sys,tarfile,tempfile,zipfile
from pathlib import Path
from .database import Database
from .fingerprints import scan

DEFAULT_DB=Path(__file__).resolve().parent/'data'/'references.sqlite3'

def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    commands={'check','check-repo','add','stats','catalog','sync','sync-llm','sync-hf','discover'}
    if argv and argv[0] not in commands and not argv[0].startswith('-'): argv.insert(0,'check')
    p=argparse.ArgumentParser(description='UNO, Bluff, Chess and LLM weight reuse checker. Offline checks; JSON output.')
    sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('check'); c.add_argument('file'); c.add_argument('--game',choices=['uno','bluff','chess','llm'],required=True)
    c.add_argument('--exclude-source'); c.add_argument('--limit',type=int,default=100)
    c.add_argument('--foss-only',action='store_true')
    c.add_argument('--include-code',action='store_true',help='Legacy code-and-weights comparison; default compares model weights only')
    c.add_argument('--context',help='Local build context for a Dockerfile; build steps are never executed')
    c.add_argument('--image-root',action='append',help='Container path to inspect in a saved image (repeatable); defaults include WORKDIR plus /app,/models,/weights')
    remote=sub.add_parser('check-repo',help='Explicit online read-only public GitHub URL + full commit SHA inspection')
    remote.add_argument('url');remote.add_argument('--commit',required=True)
    remote.add_argument('--game',choices=['uno','bluff','chess','llm'],required=True)
    remote.add_argument('--exclude-source');remote.add_argument('--limit',type=int,default=100)
    remote.add_argument('--foss-only',action='store_true')
    remote.add_argument('--include-code',action='store_true',help='Opt into legacy source comparison')
    a=sub.add_parser('add'); a.add_argument('file'); a.add_argument('--game',choices=['uno','bluff','chess','llm'],required=True)
    a.add_argument('--id',required=True); a.add_argument('--label',required=True); a.add_argument('--url',default='')
    a.add_argument('--license',default='unknown'); a.add_argument('--category',default='participant')
    a.add_argument('--include-code',action='store_true',help='Legacy full-capture indexing; default indexes model weights only')
    a.add_argument('--image-root',action='append',help='Container path to index from a saved image (repeatable)')
    s=sub.add_parser('stats'); s.add_argument('--game',choices=['uno','bluff','chess','llm'])
    cat=sub.add_parser('catalog'); cat.add_argument('--game',choices=['uno','bluff','chess','llm']); cat.add_argument('--foss-only',action='store_true')
    sy=sub.add_parser('sync'); sy.add_argument('--manifest',default=str(DEFAULT_DB.with_name('catalog.json'))); sy.add_argument('--cache',default='work/reference_cache'); sy.add_argument('--workers',type=int,default=4)
    ls=sub.add_parser('sync-llm',help='Explicit pinned public LLM acquisition; normal checks stay offline')
    ls.add_argument('--manifest',default=str(DEFAULT_DB.with_name('llm_catalog.json')));ls.add_argument('--cache',default='work/llm_reference_cache');ls.add_argument('--workers',type=int,default=2);ls.add_argument('--exact-only',action='store_true',help='Import curated host hashes without downloading full weights')
    hf=sub.add_parser('sync-hf',help='Explicit bounded live Hugging Face weight metadata acquisition')
    hf.add_argument('--db',required=True);hf.add_argument('--cache',default='work/hf-reference-cache')
    for parser in (c,remote,hf):
        parser.add_argument('--hf-search',action='append');parser.add_argument('--hf-repo',action='append')
        parser.add_argument('--online-max-repos',type=int,default=50);parser.add_argument('--online-sample',action='store_true')
        parser.add_argument('--online-full-budget-mb',type=int,default=0)
    for parser in (c,remote):
        parser.add_argument('--against',action='append',help='Compare an additional local model file/folder/image; repeatable')
        parser.add_argument('--against-db',action='append',help='Compare an additional private reference database; repeatable')
        parser.add_argument('--online',action='store_true',help='Explicit live public Hugging Face discovery; no submission upload')
        parser.add_argument('--online-db',default='work/hf-online.sqlite3');parser.add_argument('--online-cache',default='work/hf-reference-cache')
        parser.add_argument('--report',help='Save the neutral JSON evidence packet atomically')
        parser.add_argument('--provenance',action='append',help='Hash organizer-provided training/provenance files as corroborating records; repeatable, no content execution/upload')
    di=sub.add_parser('discover'); di.add_argument('--output',default='work/discovery.json')
    for parser in (c,remote,a,s,cat,sy,ls): parser.add_argument('--db',default=str(DEFAULT_DB))
    args=p.parse_args(argv)
    db=None
    try:
        if args.command=='discover':
            from .acquire import discover
            result=discover(args.output); code=0
        elif args.command=='sync':
            from .acquire import sync
            result=sync(args.manifest,args.db,args.cache,args.workers); code=0 if not result['failures'] else 20
        elif args.command=='sync-llm':
            from .llm_catalog import sync_llm
            result=sync_llm(args.manifest,args.db,args.cache,args.workers,args.exact_only);code=0 if not result['failures'] else 20
        elif args.command=='sync-hf':
            from .online import sync_hf
            result=sync_hf(args.db,args.cache,args.hf_search,args.hf_repo,args.online_max_repos,args.online_sample,args.online_full_budget_mb);code=20 if result['failures'] else 0
        else:
            db=Database(args.db,write=args.command=='add')
            if args.command=='check-repo':
                if args.limit<1:raise ValueError('limit must be positive')
                from .repository import fetch_public_repository
                with tempfile.TemporaryDirectory(prefix='chroma-repository-') as capture:
                    archive,identity=fetch_public_repository(args.url,args.commit,capture)
                    result=db.check(archive,args.game,args.exclude_source,args.limit,args.foss_only,weights_only=not args.include_code)
                    result=extra_checks(result,archive,args)
                    result['repository_capture']=identity
                    result['submission']=identity['repository_url']+'@'+identity['requested_commit']
                    if args.include_code and not result['sdk_contract']:result['warnings'].append('No root SDK manifest recognized; organizer admission/required files are separate')
                code={'no_match_in_index':0,'review_required':10,'inconclusive':20}[result['status']]
            elif args.command=='check':
                if args.limit<1: raise ValueError('limit must be positive')
                result=db.check(args.file,args.game,args.exclude_source,args.limit,args.foss_only,args.context,args.image_root,weights_only=not args.include_code)
                result=extra_checks(result,args.file,args)
                code={'no_match_in_index':0,'review_required':10,'inconclusive':20}[result['status']]
            elif args.command=='add':
                from .images import image_path,scan_image
                image_info=None
                if image_path(args.file):
                    from .source_archives import scan_source_tar
                    source_capture=scan_source_tar(args.file,args.game,weights_only=not args.include_code)
                    if source_capture:
                        if args.image_root:raise ValueError('--image-root is not applicable to a source TAR')
                        fingerprints,_,_,image_info=source_capture
                    else:fingerprints,image_info=scan_image(args.file,args.image_root,weights_only=not args.include_code)
                else:
                    if args.image_root: raise ValueError('--image-root requires a saved image TAR')
                    if args.include_code:fingerprints=scan(args.file)
                    else:
                        from .contracts import contract_info
                        from .weights import scan_weight_files
                        fingerprints,image_info=scan_weight_files(args.file,contract_info(args.file,args.game))
                if not fingerprints:raise ValueError('No model-weight payloads available to index')
                count=db.add(fingerprints,{'id':args.id,'game':args.game,'label':args.label,'url':args.url,'license':args.license,'category':args.category})
                result={'status':'indexed','artifacts':count,'source_id':args.id}; code=0
                if image_info: result['docker_context']=image_info
            elif args.command=='stats': result=db.stats(args.game); code=0
            else:
                rows=[dict(x) for x in db.conn.execute('SELECT * FROM sources ORDER BY game,id')]
                if args.game: rows=[x for x in rows if x['game'] in {args.game,'llm'}]
                if args.foss_only: rows=[x for x in rows if x['category']=='foss_reference']
                result={'sources':rows}; code=0
        if args.command in {'check','check-repo'}:
            from .evidence import save
            if args.report:
                destination=Path(args.report).resolve()
                protected=[args.db,*list(args.against_db or []),*list(args.against or []),*list(args.provenance or [])]
                if args.online:protected.append(args.online_db)
                if args.command=='check':protected.append(args.file)
                for value in protected:
                    protected_path=Path(value).resolve()
                    if destination==protected_path or (protected_path.is_dir() and destination.is_relative_to(protected_path)):raise ValueError('report must not overwrite or modify an inspected artifact/index')
                save(args.report,result)
        print(json.dumps(result,ensure_ascii=True,indent=2)); return code
    except (ValueError,OSError,sqlite3.Error,tarfile.TarError,EOFError,zipfile.BadZipFile,RecursionError,RuntimeError) as e:
        print(json.dumps({'schema_version':1,'status':'error','error':str(e)})); return 2
    finally:
        if db: db.close()

def extra_checks(result,path,args):
    from .evidence import finalize,merge,file_hash
    if args.provenance:
        if len(args.provenance)>32:raise ValueError('provenance capture count limit exceeded')
        result['provenance_captures']=[]
        for value in args.provenance:
            capture=Path(value)
            if not capture.is_file() or capture.is_symlink() or capture.stat().st_size>64*1024**2:raise ValueError('provenance input must be a regular file no larger than 64 MiB')
            result['provenance_captures'].append({'name':capture.name,'bytes':capture.stat().st_size,'sha256':file_hash(capture),'contents_authenticated':False,'meaning':'Corroborating file identity only. Logs/configuration can be fabricated; this does not prove independent training or misconduct.'})
    indexes=[('primary',args.db)];additional=list(args.against_db or [])
    if len(additional)>32:raise ValueError('additional reference index count limit exceeded')
    if args.online:
        if Path(args.online_db).resolve()==Path(args.db).resolve():raise ValueError('online acquisition must use a separate private index')
        from .online import sync_hf
        lookup=sync_hf(args.online_db,args.online_cache,args.hf_search,args.hf_repo,args.online_max_repos,args.online_sample,args.online_full_budget_mb)
        result['online_lookup']=lookup;additional.append(args.online_db)
        if lookup['failures']:
            result['warnings'].append('Online lookup was incomplete; inspect online_lookup.failures')
            if not result['match_count']:result['status']='inconclusive'
    for number,reference in enumerate(additional):
        other=Database(reference)
        try:extra=other.check(path,args.game,args.exclude_source,args.limit,args.foss_only,image_roots=getattr(args,'image_root',None),weights_only=not args.include_code)
        finally:other.close()
        label='additional-index-'+str(number+1);result=merge(result,extra,label,args.limit);indexes.append((label,reference))
    if args.against:
        if len(args.against)>32:raise ValueError('local comparison capture limit exceeded')
        with tempfile.TemporaryDirectory(prefix='chroma-comparisons-') as folder:
            private=Database(Path(folder)/'comparisons.sqlite3',write=True)
            try:
                from .images import image_path,scan_image
                from .source_archives import scan_source_tar
                from .contracts import contract_info
                from .weights import scan_weight_files
                for number,reference in enumerate(args.against):
                    if image_path(reference):
                        capture=scan_source_tar(reference,args.game,True)
                        fps=capture[0] if capture else scan_image(reference,weights_only=True)[0]
                    else:fps=scan_weight_files(reference,contract_info(reference,args.game))[0]
                    if not fps:raise ValueError('local comparison has no readable weight payload: '+reference)
                    private.add(fps,{'id':'local-comparison-'+str(number+1),'game':args.game,'label':Path(reference).name,'category':'private_comparison','details':{'capture_role':'Organizer-provided comparison; independent training or allowed reuse may explain matches'}})
                result=merge(result,private.check(path,args.game,args.exclude_source,args.limit,image_roots=getattr(args,'image_root',None),weights_only=not args.include_code),'local-model-captures',args.limit)
                indexes.append(('local-model-captures',private.path))
                result=finalize(result,indexes)
            finally:private.close()
    else:result=finalize(result,indexes)
    return result
