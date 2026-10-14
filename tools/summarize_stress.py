"""Aggregate observation counts without treating legitimate matches as cheating."""
import argparse,json
from pathlib import Path

def summarize(paths):
    runs=[json.loads(Path(p).read_text(encoding='utf-8-sig')) for p in paths]
    categories={};errors=[]
    for run in runs:
        errors.extend(run['violations'])
        assert run['reference_indexes_unchanged_during_checks']
        assert run['automatic_accusations']==0
        for kind,row in run['summary'].items():
            item=categories.setdefault(kind,{'cases':0,'matches_observed':0})
            for key in item:item[key]+=row[key]
        for row in run['parallel_cli']+run['malformed_cli']:
            assert row['valid_json'] and row['stderr_empty']
    independent=[v for k,v in categories.items() if k in ('independent_training','deterministic_independent_training','convergent_independent_training')]
    copies=[categories[k] for k in ('copied_transform','large_copy','known_copy_residual')]
    return {'scanner_versions':sorted({r['scanner_version'] for r in runs}),'runs':len(runs),'seeds':[r['seed'] for r in runs],
            'total_stress_cases':sum(r['total_cases'] for r in runs),'categories':categories,
            'observation_matrix_including_ambiguous_training':{'known_copy_with_match':sum(r['matches_observed'] for r in copies),'known_copy_without_match':sum(r['cases']-r['matches_observed'] for r in copies),'all_independent_training_with_match':sum(r['matches_observed'] for r in independent),'all_independent_training_without_match':sum(r['cases']-r['matches_observed'] for r in independent)},
            'malformed_cli_cases':sum(len(r['malformed_cli']) for r in runs),'parallel_cli_cases':sum(len(r['parallel_cli']) for r in runs),
            'automatic_accusations':0,'violations':errors,'reports':[Path(p).name for p in paths],
            'interpretation':'All independent-training observations include deterministic/convergent legitimate matches. A match would be a false accusation if automatically treated as cheating; this scanner never makes that decision. These fixtures do not estimate a real-world FP/FN rate.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reports',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    result=summarize(args.reports);args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result,indent=2));raise SystemExit(bool(result['violations']))
