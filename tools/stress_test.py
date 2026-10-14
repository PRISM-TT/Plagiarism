"""Seeded offline FP/FN stress experiment; observations are never accusations.

Trains small NumPy models, exercises copied transformations and archive readers,
and runs CLI workers under timeouts. No participant or SDK code is executed.
"""
import argparse,concurrent.futures,hashlib,io,json,os,statistics,struct,subprocess,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
import numpy as np
from test_checker import safetensors,archive,tar_archive,saved_image,oci_image
from chroma_guard.database import Database
from chroma_guard.weights import scan_weight_files
from chroma_guard.fingerprints import Fingerprint
from chroma_guard import __version__


def train(family,seed,data_seed,epochs=160):
    data=np.random.default_rng(data_seed);init=np.random.default_rng(seed)
    x=data.normal(size=(96,32)).astype('<f4');teacher=data.normal(size=(32,64)).astype('<f4')*.2
    target=x@teacher
    if family=='linear':
        w=init.normal(size=(32,64)).astype('<f4')*.2
        def predict():return x@w
    elif family=='mlp':
        a=init.normal(size=(32,16)).astype('<f4')*.15;b=init.normal(size=(16,64)).astype('<f4')*.15
        def predict():return np.tanh(x@a)@b
    else:
        a=init.normal(size=(4,32)).astype('<f4')*.15;b=init.normal(size=(64,4)).astype('<f4')*.15
        def predict():return x@a.T@b.T
    initial=float(np.mean((predict()-target)**2))
    for _ in range(epochs):
        error=(predict()-target)/len(x)
        if family=='linear':w-=np.float32(.05)*(x.T@error)
        elif family=='mlp':
            hidden=np.tanh(x@a);da=x.T@((error@b.T)*(1-hidden**2));db=hidden.T@error
            a-=np.float32(.05)*da;b-=np.float32(.05)*db
        else:
            da=(error@b).T@x;db=error.T@(x@a.T)
            a-=np.float32(.05)*da;b-=np.float32(.05)*db
    final=float(np.mean((predict()-target)**2))
    assert np.isfinite(final) and final<initial,(family,seed,initial,final)
    if family=='linear':arrays={'policy.weight':w}
    elif family=='mlp':arrays={'policy.input.weight':a,'policy.output.weight':b}
    else:arrays={'policy.lora_A.weight':a,'policy.lora_B.weight':b}
    return arrays,{'initial_mse':initial,'final_mse':final,'epochs':epochs}


def run(seed=144031,per_family=200,copies_per_kind=25,fuzz_count=200):
    started=time.perf_counter();rng=np.random.default_rng(seed);results=[];violations=[];training=[]
    with tempfile.TemporaryDirectory(prefix='chroma-stress-') as directory:
        root=Path(directory);db_path=root/'refs.sqlite3';db=Database(db_path,write=True)
        def write(name,raw):
            p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw);return p
        def index(path,identity):db.add(scan_weight_files(path)[0],{'id':identity,'game':'llm','label':identity})
        reference={};reference_seed=seed+9001;shared_data=seed+401
        for family in ('linear','mlp','lora'):
            values,loss=train(family,reference_seed,shared_data);reference[family]=values;training.append({'family':family,'seed':reference_seed,'data_seed':shared_data,**loss})
            index(write(f'{family}.safetensors',safetensors(values)),family)
        converged,_=train('linear',reference_seed,shared_data,epochs=2000)
        index(write('converged.safetensors',safetensors(converged)),'converged-independent-reference')
        factors={f'module.{i}.lora_{role}.weight':rng.normal(size=(8,128) if role=='A' else (128,8)).astype('<f4') for i in range(3) for role in ('A','B')}
        raw=safetensors(factors);original=write('copy-reference.safetensors',raw);index(original,'copy-reference')
        sampledb=Database(root/'samples.sqlite3',write=True);fp=scan_weight_files(original)[0][0]
        sampledb.add([Fingerprint(fp.path,fp.sha256,fp.size,kind='weights',features={k:v for k,v in fp.features.items() if k.startswith('llm_')})],{'id':'sample-only','game':'llm','label':'Sample-only control'})
        before=hashlib.sha256(db_path.read_bytes()).hexdigest()
        def record(name,category,path,index=db,extra=None):
            t=time.perf_counter();report=index.check(path,'chess',weights_only=True,limit=12)
            assert report['plagiarism_verdict'] is None
            assert report['coverage']['originality_established'] is False
            assert all(m['human_decision'] is None and not m['cheating_established'] for m in report['matches'])
            item={'case':name,'category':category,'status':report['status'],'match_observed':bool(report['match_count']),
                  'methods':sorted({m['method'] for m in report['matches']}),'seconds':round(time.perf_counter()-t,6)}
            if extra:item.update(extra)
            results.append(item);return report
        # Independent training: same architectures, both shared and different data.
        for family in reference:
            for i in range(per_family):
                data_seed=shared_data if i<per_family//2 else seed+5000+i
                values,loss=train(family,seed+10000+i,data_seed)
                record(f'{family}-{i}','independent_training',write('trained.safetensors',safetensors(values)),extra={'family':family,'seed':seed+10000+i,'data_seed':data_seed,**loss})
            values,loss=train(family,reference_seed,shared_data)
            assert all(np.array_equal(values[k],v) for k,v in reference[family].items())
            record(f'{family}-identical-independent-run','deterministic_independent_training',write('deterministic.safetensors',safetensors(values)),extra=loss)
            for i in range(20):
                copied={k:v.copy() for k,v in reference[family].items()}
                if family=='lora':copied={k:v*(2 if '.lora_A.' in k else .5) for k,v in copied.items()}
                else:copied={k:v+np.float32(1e-5*(i+1)) for k,v in copied.items()}
                report=record(f'trained-copy-{family}-{i}','copied_transform',write('trained-copy.safetensors',safetensors(copied,{'run':str(i)})))
                if not report['matches']:violations.append(f'Expected trained-copy detection: {family}-{i}')
        for i in range(12):
            values,loss=train('linear',seed+21000+i,shared_data,epochs=2000)
            record(f'converged-independent-{i}','convergent_independent_training',write('convergent.safetensors',safetensors(values)),extra={'seed':seed+21000+i,'data_seed':shared_data,**loss})
            fresh,_=train('mlp',seed+22000+i,seed+62000+i)
            folder=root/'framework';write('framework/model.py',b'import torch\n# Identical framework code is outside weight scope.\n')
            write('framework/weights/model.safetensors',safetensors(fresh))
            record(f'same-framework-fresh-{i}','shared_framework_control',folder)
        # Ordinary common initialization and legitimate partial reuse are ambiguous.
        for i in range(24):
            fresh=rng.normal(size=(8,128)).astype('<f4')
            record(f'shared-component-{i}','permitted_shared_component',write('shared.safetensors',safetensors({'common':next(iter(factors.values())),'trained':fresh})))
            uninformative={'m.lora_A.weight':rng.normal(size=(8,128)).astype('<f4'),'m.lora_B.weight':np.zeros((128,8),dtype='<f4')}
            record(f'zero-update-{i}','uninformative_control',write('zero.safetensors',safetensors(uninformative)))
        # Known copying, with export and algebra transformations; variation in seeds/metadata.
        kinds=('renamed','scaled','permuted','rotated','noise','transpose','flatten','float64_npz','float16_export','bfloat16_export','docker_layers','oci')
        for kind in kinds:
            for i in range(copies_per_kind):
                values={k:v.copy() for k,v in factors.items()}
                if kind=='renamed':values={f'new.{j}':v for j,v in enumerate(values.values())}
                elif kind=='scaled':values={k:v*(2**(i%5+1) if '.lora_A.' in k else 2**(-(i%5+1))) for k,v in values.items()}
                elif kind=='permuted':
                    order=rng.permutation(8);values={k:(v[order,:] if '.lora_A.' in k else v[:,order]) for k,v in values.items()}
                elif kind=='rotated':
                    matrix=np.eye(8,dtype='<f4');matrix[0,1]=.05*(i+1);inverse=np.linalg.inv(matrix)
                    values={k:(matrix@v if '.lora_A.' in k else v@inverse) for k,v in values.items()}
                elif kind=='noise':values={k:v+np.float32(1e-5*(i+1)) for k,v in values.items()}
                elif kind=='transpose':values={k:v.T for k,v in values.items()}
                elif kind=='flatten':values={k:v.reshape(-1) for k,v in values.items()}
                payload=safetensors(values,{'case':f'{kind}-{i}'})
                if kind=='float64_npz':
                    out=io.BytesIO();np.savez(out,**{k:v.astype('<f8') for k,v in values.items()});payload=out.getvalue();suffix='.npz'
                elif kind in ('float16_export','bfloat16_export'):
                    header={};body=bytearray();dtype='F16' if kind=='float16_export' else 'BF16'
                    for key,value in values.items():
                        if dtype=='F16':stored=value.astype('<f2')
                        else:
                            bits=value.view('<u4');stored=((bits+np.uint32(0x7fff)+((bits>>16)&1))>>16).astype('<u2')
                        start=len(body);body.extend(stored.tobytes());header[key]={'dtype':dtype,'shape':list(value.shape),'data_offsets':[start,len(body)]}
                    h=json.dumps(header).encode();h+=b' '*((-len(h))%8);payload=struct.pack('<Q',len(h))+h+body;suffix='.safetensors'
                elif kind=='docker_layers':
                    payload=saved_image([tar_archive([('app/adapter_model.safetensors',b'obsolete')]),tar_archive([('app/adapter_model.safetensors',payload)])]);suffix='.tar'
                elif kind=='oci':payload=oci_image(tar_archive([('app/adapter_model.safetensors',payload)]));suffix='.tar'
                else:suffix='.safetensors'
                report=record(f'{kind}-{i}','copied_transform',write('copy'+suffix,payload))
                if not report['matches']:violations.append(f'Expected detection: {kind}-{i}')
        # An explicit residual FN: edit public deterministic prefixes in a sampled-only index.
        tweaked={k:v.copy() for k,v in factors.items()}
        for v in tweaked.values():v.flat[0]+=np.float32(1e-5)
        record('prefix-edit-sampled-reference','known_copy_residual',write('edited.safetensors',safetensors(tweaked)),index=sampledb)
        # Repeat and parallel CLI scans use distinct read-only SQLite connections.
        def worker(path):
            t=time.perf_counter()
            try:
                process=subprocess.run([sys.executable,str(ROOT/'check_model.py'),str(path),'--game','chess','--db',str(db_path),'--limit','2'],capture_output=True,text=True,timeout=20,cwd=ROOT)
                response=json.loads(process.stdout)
                assert process.returncode in (0,10,20,2)
                assert response['status'] in ('no_match_in_index','review_required','inconclusive','error')
                assert response.get('plagiarism_verdict') is None
                if 'review_policy' in response:assert not response['review_policy']['automatic_penalty']
                return {'exit_code':process.returncode,'status':response['status'],'valid_json':True,'stderr_empty':not process.stderr,'seconds':round(time.perf_counter()-t,6)}
            except (subprocess.TimeoutExpired,ValueError,AssertionError) as e:
                return {'valid_json':False,'exception':type(e).__name__,'error':str(e),'seconds':round(time.perf_counter()-t,6)}
        repetitions=[]
        for _ in range(64):repetitions.append(record('repeated-copy','repeat',original))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:parallel=list(pool.map(worker,[original]*64))
        if any(not r.get('valid_json') or r.get('exit_code')!=10 or not r.get('stderr_empty') for r in parallel):violations.append('Concurrent CLI contract failed')
        # Bounded mutations/truncations; unknown bytes may be opaque, never guilt.
        malformed=[]
        for i in range(fuzz_count):
            choice=i%10
            if choice==0:payload=raw[:int(rng.integers(1,len(raw)))];suffix='.safetensors'
            elif choice==1:
                payload=bytearray(raw);payload[:8]=struct.pack('<Q',2**63+int(rng.integers(10000)));payload=bytes(payload);suffix='.safetensors'
            elif choice==2:payload=rng.bytes(int(rng.integers(1,2048)));suffix='.npz'
            elif choice==3:payload=archive([('../escape.npy',rng.bytes(20))]);suffix='.zip'
            elif choice==4:payload=b'{"game":{},"models":[]}';suffix='.json'
            elif choice==5:payload=rng.bytes(1024);suffix='.msgpack'
            elif choice==6:payload=rng.bytes(1024);suffix='.onnx'
            elif choice==7:payload=rng.bytes(1024);suffix='.h5'
            elif choice==8:payload=saved_image([tar_archive([('app/model.safetensors',raw)])])[:int(rng.integers(1,5000))];suffix='.tar'
            else:payload=b'GGUF'+rng.bytes(1024);suffix='.gguf'
            malformed.append(write(f'fuzz/{i}'+suffix,payload))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:fuzz=list(pool.map(worker,malformed))
        if any(not r.get('valid_json') or not r.get('stderr_empty') for r in fuzz):violations.append('Malformed CLI contract failed')
        # Moderately large storage; not an 8-GiB or 512-MiB admission benchmark.
        big={f'block.{i}.weight':rng.normal(size=(256,1024)).astype('<f4') for i in range(16)}
        bigraw=safetensors(big);bigpath=write('large.safetensors',bigraw)
        # Close read-only audit interval before deliberately adding this reference.
        assert before==hashlib.sha256(db_path.read_bytes()).hexdigest()
        index(bigpath,'large');before_large=hashlib.sha256(db_path.read_bytes()).hexdigest()
        record('large-renamed','large_copy',write('large-renamed.safetensors',safetensors({f'renamed.{i}':v for i,v in enumerate(big.values())})),extra={'payload_bytes':len(bigraw)})
        record('large-layered-image','large_copy',write('large.tar',saved_image([tar_archive([('app/weights/model.safetensors',bigraw)])])),extra={'payload_bytes':len(bigraw)})
        assert before_large==hashlib.sha256(db_path.read_bytes()).hexdigest()
        # Many same-geometry candidates and source aliases, without silent candidate caps.
        for i in range(128):
            values={'candidate.lora_A.weight':rng.normal(size=(8,128)).astype('<f4'),'candidate.lora_B.weight':rng.normal(size=(128,8)).astype('<f4')}
            index(write('candidate.safetensors',safetensors(values)),f'candidate-{i}')
        for i in range(64):index(original,f'alias-{i}')
        candidates_before=hashlib.sha256(db_path.read_bytes()).hexdigest()
        transformed={k:v*(2 if '.lora_A.' in k else .5) for k,v in factors.items()}
        report=record('many-candidates-copy','candidate_stress',write('candidate-copy.safetensors',safetensors(transformed)),extra={'same_geometry_extra_references':128,'extra_aliases':64})
        if not report['matches']:violations.append('Copy lost among many candidates')
        report=record('many-candidates-fresh','candidate_stress_control',write('candidate-fresh.safetensors',safetensors({k:rng.normal(size=v.shape).astype('<f4') for k,v in factors.items()})))
        if report['matches']:violations.append('Fresh candidate stress control unexpectedly matched')
        assert candidates_before==hashlib.sha256(db_path.read_bytes()).hexdigest()
        sampledb.close();db.close()
    independent=[r for r in results if r['category']=='independent_training']
    copying=[r for r in results if r['category'] in ('copied_transform','large_copy','known_copy_residual')]
    summaries={}
    for category in sorted({r['category'] for r in results}):
        rows=[r for r in results if r['category']==category];times=[r['seconds'] for r in rows]
        summaries[category]={'cases':len(rows),'matches_observed':sum(r['match_observed'] for r in rows),'median_seconds':statistics.median(times),'max_seconds':max(times)}
    flagged=[r['case'] for r in independent if r['match_observed']]
    missed=[r['case'] for r in copying if not r['match_observed']]
    return {'scanner_version':__version__,'seed':seed,'configuration':{'independent_per_family':per_family,'copies_per_kind':copies_per_kind,'fuzz_cases':fuzz_count,'concurrent_workers':4,'worker_timeout_seconds':20},
            'status':'failed' if violations else 'passed_with_documented_ambiguity_and_residual_misses','violations':violations,
            'total_cases':len(results)+len(parallel)+len(fuzz),'summary':summaries,
            'observation_confusion_matrix':{'known_copies_with_match':len(copying)-len(missed),'known_copies_without_match':len(missed),'independent_training_with_match':len(flagged),'independent_training_without_match':len(independent)-len(flagged)},
            'independent_training_matches':flagged,'missed_copy_cases':missed,
            'automatic_accusations':0,'reference_indexes_unchanged_during_checks':True,
            'parallel_cli':parallel,'malformed_cli':fuzz,'cases':results,'reference_training':training,'elapsed_seconds':round(time.perf_counter()-started,3),
            'interpretation':'This is a fixture observation matrix, not a population plagiarism classifier. Separate deterministic, convergent and permitted-shared-component rows retain legitimate-match ambiguity, rather than hiding it in the headline different-seed controls. No zero-FP promise: all matches need a human. Missing sampled prefixes demonstrate a known false negative.',
            'limits':['Small synthetic trained models; no gameplay or task strength measured','16-MiB model payload and four concurrent CLI workers, not maximum-file or production-load certification','Fuzzing is bounded mutation testing, not exhaustive parser/security proof','Offline experiment; live lookup is separately tested','No peak-memory measurement or originality guarantee']}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=144031);p.add_argument('--per-family',type=int,default=200);p.add_argument('--copies-per-kind',type=int,default=25);p.add_argument('--fuzz-count',type=int,default=200);args=p.parse_args()
    report=run(args.seed,args.per_family,args.copies_per_kind,args.fuzz_count)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('cases','parallel_cli','malformed_cli','reference_training')},indent=2))
    raise SystemExit(bool(report['violations']))
