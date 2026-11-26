"""Aggregate external rubric judgments. This script does not run a VLM.

Input JSONL: {id, judgments:[{criterion_id,status,evidence_intervals_seconds,
reason,judge_model}], costs:{generation_calls,generated_seconds,vlm_calls}}.
Missing criteria are uncertain; unknown case/criterion IDs and duplicates error.
"""
import argparse, collections, json, pathlib

def aggregate(dataset,records):
 cases={x['id']:x for x in dataset}; supplied={}
 for r in records:
  if r['id'] not in cases:raise ValueError('Unknown case '+r['id'])
  if r['id'] in supplied:raise ValueError('Duplicate case '+r['id'])
  supplied[r['id']]=r
 summaries=[]
 for cid,task in cases.items():
  required={c['id']:c for c in task['rubric']};judgments={}
  for j in supplied.get(cid,{}).get('judgments',[]):
   k=j['criterion_id']
   if k not in required:raise ValueError(f'{cid}: unknown criterion {k}')
   if k in judgments:raise ValueError(f'{cid}: duplicate criterion {k}')
   if j['status'] not in {'pass','fail','uncertain'}:raise ValueError('Invalid status')
   if j['status'] in {'pass','fail'}:
    if not j.get('reason') or not j.get('judge_model'):raise ValueError('Judgment needs reason and judge_model')
    evidence=j.get('evidence_intervals_seconds',[])
    if not evidence:raise ValueError('Pass/fail needs timestamped evidence; absence findings must cite searched intervals')
    for a,b in evidence:
     if not (0<=a<b<=task['duration_seconds']+0.75):raise ValueError('Invalid evidence interval')
   judgments[k]=j
  cats=collections.defaultdict(list);critical=[]
  for k,c in required.items():
   status=judgments.get(k,{}).get('status','uncertain');cats[c['category']].append(status)
   if c['critical']:critical.append(status)
  metrics={}
  for cat,s in cats.items():
   n=len(s);metrics[cat]={'lower_bound':s.count('pass')/n,'coverage':(n-s.count('uncertain'))/n,'uncertain_rate':s.count('uncertain')/n,'counts':dict(collections.Counter(s))}
  summaries.append({'id':cid,'split':task['split'],'variant':task['variant'],'judgment_present':cid in supplied,
   'confirmed_success':bool(critical) and all(s=='pass' for s in critical),
   'confirmed_failure':any(s=='fail' for s in critical),'unresolved':not any(s=='fail' for s in critical) and 'uncertain' in critical,
   'metrics':metrics,'costs':supplied.get(cid,{}).get('costs',{})})
 groups={}
 for split in sorted({x['split'] for x in summaries}):
  for variant in sorted({x['variant'] for x in summaries}):
   rows=[x for x in summaries if x['split']==split and x['variant']==variant]
   if not rows:continue
   cats=set(k for x in rows for k in x['metrics']);n=len(rows)
   groups[split+'/'+variant]={'cases':n,'judgment_cases':sum(x['judgment_present'] for x in rows),
    'critical_success_rate':sum(x['confirmed_success'] for x in rows)/n,
    'confirmed_failure_rate':sum(x['confirmed_failure'] for x in rows)/n,
    'unresolved_rate':sum(x['unresolved'] for x in rows)/n,
    'macro_metrics':{cat:{metric:sum(x['metrics'][cat][metric] for x in rows if cat in x['metrics'])/sum(cat in x['metrics'] for x in rows)
       for metric in ['lower_bound','coverage','uncertain_rate']} for cat in sorted(cats)},
    'reported_cost_totals':{k:sum(x['costs'].get(k,0) for x in rows) for k in ['generation_calls','generated_seconds','vlm_calls']},
    'cost_reporting_coverage':{k:sum(k in x['costs'] for x in rows)/n for k in ['generation_calls','generated_seconds','vlm_calls']}}
 return {'protocol':'vbstory-rubric-v1','missing_judgment_policy':'uncertain; never exclude from denominator','groups':groups,'cases':summaries}

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--judgments',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 read=lambda s:[json.loads(l) for l in pathlib.Path(s).read_text().splitlines() if l.strip()]
 pathlib.Path(a.output).write_text(json.dumps(aggregate(read(a.dataset),read(a.judgments)),ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
