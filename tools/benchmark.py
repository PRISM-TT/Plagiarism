"""Compare warm offline scans with an explicitly supplied prior installation."""
import argparse,json,os,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
WORKER='''import hashlib,json,statistics,sys,time
from pathlib import Path
import chroma_guard
from chroma_guard.database import Database
from chroma_guard.cli import DEFAULT_DB
db=Database(DEFAULT_DB);before=hashlib.sha256(DEFAULT_DB.read_bytes()).hexdigest();rows=[]
for name in sys.argv[1:]:
 p=Path(name);db.check(p,'chess',weights_only=True);times=[]
 for i in range(9):
  t=time.perf_counter();report=db.check(p,'chess',weights_only=True);times.append(time.perf_counter()-t)
 rows.append({'input_name':p.name,'bytes':p.stat().st_size if p.is_file() else None,'status':report['status'],'warm_median_seconds':statistics.median(times),'minimum_seconds':min(times),'maximum_seconds':max(times)})
assert before==hashlib.sha256(DEFAULT_DB.read_bytes()).hexdigest();db.close()
print(json.dumps({'version':chroma_guard.__version__,'reference_sha256':before,'cases':rows}))
'''

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--input',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 measured=[]
 with tempfile.TemporaryDirectory(prefix='chroma-benchmark-') as cwd:
  for module_path in (args.baseline.resolve(),ROOT):
   env=os.environ.copy();env['PYTHONPATH']=str(module_path)+os.pathsep+env.get('PYTHONPATH','')
   process=subprocess.run([sys.executable,'-c',WORKER,*map(lambda x:str(x.resolve()),args.input)],cwd=cwd,env=env,capture_output=True,text=True,check=True,timeout=120)
   measured.append(json.loads(process.stdout))
 result={'scope':'Nine warm read-only scans after one warm-up per input; same host, single BLAS thread. Excludes dependency startup, database opening and online acquisition. Different releases use their own bundled index and feature coverage.',
         'baseline':measured[0],'current':measured[1],'comparisons':[{'input_name':b['input_name'],'median_ratio_current_to_baseline':c['warm_median_seconds']/b['warm_median_seconds'],'extra_seconds':c['warm_median_seconds']-b['warm_median_seconds']} for b,c in zip(measured[0]['cases'],measured[1]['cases'])],
         'limits':'Small real fixtures only; no maximum-size, peak-memory or production throughput claim.'}
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result,indent=2))
