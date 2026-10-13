"""Read SDK manifests without importing participant code."""
import json, zipfile
from pathlib import Path, PurePosixPath

def contract_info(path, game):
    path=Path(path); raw=None; location=None
    if path.is_dir():
        manifest=path/'submission.json'
        if manifest.is_file():
            if manifest.is_symlink(): raise ValueError('submission manifest symlink rejected')
            if manifest.stat().st_size>65536: raise ValueError('submission manifest exceeds 64 KiB')
            raw=manifest.read_bytes(); location='submission.json'
    elif path.name=='submission.json':
        if path.stat().st_size>65536: raise ValueError('submission manifest exceeds 64 KiB')
        raw=path.read_bytes(); location=path.name
    elif path.is_file() and path.stat().st_size<=512*1024*1024 and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            infos=z.infolist()
            # Recognize only root or a single archive wrapper directory, not templates.
            roots=[i for i in infos if i.filename.rstrip('/').endswith('submission.json')
                   and len(PurePosixPath(i.filename).parts)<=2]
            if len(roots)==1:
                item=roots[0]
                if item.file_size>65536: raise ValueError('submission manifest exceeds 64 KiB')
                raw=z.read(item); location=item.filename
    if raw is None: return None
    return contract_bytes(raw,location,game)

def contract_bytes(raw, location, game):
    """Scope-check a captured manifest; organizer admission remains separate."""
    try: data=json.loads(raw.decode('utf-8-sig'))
    except (ValueError,UnicodeError) as e: raise ValueError('invalid submission.json: '+str(e))
    if not isinstance(data,dict): raise ValueError('submission.json must be an object')
    is_chess=str(data.get('protocol','')).startswith('chess.')
    if is_chess and game not in {'chess','llm'}:raise ValueError('Chess SDK submission requires --game chess or llm')
    known={'triad-uno-v1':'uno','triad-bluff-v1':'bluff','triad-chess-v1':'chess','chess':'chess'}
    declared=data.get('game')
    if declared in known and known[declared]!=game and not (game=='llm' and known[declared]=='chess'): raise ValueError('SDK manifest game differs from --game')
    models=data.get('models')
    if is_chess:
        models=[] if models is None else models
        if not isinstance(models,list):raise ValueError('models must be an array')
        for key in ('adapter','adapter_path'):
            value=data.get(key)
            if isinstance(value,str):models=[*models,value]
        if declared is None:declared='triad-chess-v1'
    return {'location':location,'game':declared,'protocol_version':data.get('protocol_version'),
            'declared_models':models,
            'validation':'scope check only; organizer admission is separate'}

def starter_hashes(game):
    file=Path(__file__).parent/'data'/'sdk_starters.json'
    if not file.is_file(): return set()
    data=json.loads(file.read_text(encoding='utf-8'))
    return {x['sha256'] for x in data['games'].get(game,{}).get('source_files',[])}
