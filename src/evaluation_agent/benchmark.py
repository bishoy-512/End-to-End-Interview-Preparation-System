"""Live judge benchmark. Synthetic reference fixtures by default; --live-rag for integration."""
import argparse
import json
import statistics
import time
from pathlib import Path
from orchestrator.agents.real import RealEvaluation

DATA = Path(__file__).parent / 'data' / 'evaluation_dataset.json'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--live-rag', action='store_true')
    parser.add_argument('--output', default='evaluation_results.json')
    args = parser.parse_args()
    if args.repeats < 1 or (args.limit is not None and args.limit < 1):
        parser.error('repeats and limit must be positive')
    cases = json.loads(DATA.read_text(encoding='utf-8'))[:args.limit]
    rows = []
    for case in cases:
        ev = RealEvaluation(retrieve_context=None if args.live_rag else lambda q: case['reference_context'])
        runs = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            try:
                result = ev.evaluate(case['question'],case['answer'])
                runs.append({'result':result,'seconds':round(time.perf_counter()-start,3)})
            except Exception as exc:
                runs.append({'error_type':type(exc).__name__, 'seconds':round(time.perf_counter()-start,3)})
        scores = [r['result']['score'] for r in runs if 'result' in r]
        lo,hi = case['expected_score_range']
        rows.append({'case_id':case['case_id'],'label':case['expected_label'],'expected_range':[lo,hi], 'runs':runs,
                     'mean_score':statistics.mean(scores) if scores else None,
                     'spread':max(scores)-min(scores) if len(scores)>1 else None,
                     'range_hits':sum(lo <= s <= hi for s in scores), 'valid_runs':len(scores)})
        print(case['case_id'], scores, flush=True)
        # Save progressively so interrupted API runs retain their evidence.
        Path(args.output).write_text(json.dumps({'cases':rows},indent=2),encoding='utf-8')
    valid = sum(r['valid_runs'] for r in rows)
    attempted = len(rows)*args.repeats
    repeated = [r for r in rows if r['spread'] is not None and r['valid_runs']==args.repeats]
    gaps = [max(r['expected_range'][0]-s['result']['score'], s['result']['score']-r['expected_range'][1],0) for r in rows for s in r['runs'] if 'result' in s]
    # Report blank answers separately; their deterministic scores inflate aggregate quality.
    nonempty = [r for r in rows if r['label']!='empty']
    ne_valid = sum(r['valid_runs'] for r in nonempty)
    ne_repeated = [r for r in repeated if r['label']!='empty']
    summary = {'mode':'live_rag' if args.live_rag else 'reference_fixtures', 'attempted_runs':attempted,
               'valid_runs':valid,'failed_runs':attempted-valid,
               'range_agreement_nonempty':sum(r['range_hits'] for r in nonempty)/ne_valid if ne_valid else None,
               'mean_distance_outside_expected_range':statistics.mean(gaps) if gaps else None,
               'consistency_cases_nonempty':len(ne_repeated),
               'consistency_within_one_point_nonempty':sum(r['spread']<=1 for r in ne_repeated)/len(ne_repeated) if ne_repeated else None}
    Path(args.output).write_text(json.dumps({'summary':summary,'cases':rows},indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__ == '__main__': main()
