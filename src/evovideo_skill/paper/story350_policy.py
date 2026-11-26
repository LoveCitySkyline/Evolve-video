"""Offline candidate-policy V2. No generation, network, image or file mutation API.

Prediction takes only source A, goal B and pre-known shot costs. Original D/E
potential outcomes may be used for training targets and retrospective scoring,
never for prediction/acquisition. This is not a new independent visual review.
"""
import hashlib
import json
import numpy as np

B_FIELDS=('preference','magnitude','severe_new_failure','unknown_could_reverse_preference')
A_FIELDS=('earliest_defect','boundary_reset','progress','visible_identity_drift',
 'state_or_custody_break','direct_quality','reset_location','reset_fraction',
 'endpoint','remaining_gap','last_precondition','last_repair_coverage',
 'evidence_detail_limit','task_state_property','final_action_type','final_state_changes',
 'requires_actor_transfer','requires_small_contact','requires_spatial_route','shot_horizon')
FEATURE_KEYS={*('A:'+k for k in A_FIELDS),*('B:'+k for k in B_FIELDS),'cost:carry'}

def check_features(rows):
    for row in rows:
        assert set(row)==FEATURE_KEYS
        assert all(isinstance(x,str) and 0<len(x)<100 for x in row.values())
        assert row['cost:carry'] in ('2','3','5')

def feature_row(a,b,cost):
    assert set(a)==set(A_FIELDS) and type(cost) is int and cost in (2,3,5)
    row={'A:'+k:str(v) for k,v in sorted(a.items())}
    row.update({'B:'+k:str(b[k]) for k in B_FIELDS})
    row['cost:carry']=str(cost)
    check_features([row])
    return row

def fit_ridge(rows,targets,alpha):
    # Vocabulary, centering and fit are train-only, separately within each fold.
    check_features(rows)
    assert len(rows)==len(targets) and alpha>0 and np.isfinite(targets).all()
    names=sorted({k+'='+v for row in rows for k,v in row.items()})
    X=encode(rows,names)
    mu=X.mean(axis=0); y=np.asarray(targets,float); ym=float(y.mean())
    z=X-mu
    coef=np.linalg.solve(z.T@z+alpha*np.eye(len(names)),z.T@(y-ym))
    return {'names':names,'mean':mu.tolist(),'coefficient':coef.tolist(),'intercept':ym,'alpha':alpha}

def encode(rows,names):
    check_features(rows)
    pos={x:i for i,x in enumerate(names)}
    X=np.zeros((len(rows),len(names)))
    for i,row in enumerate(rows):
        for k,v in row.items():
            key=k+'='+v
            if key in pos:X[i,pos[key]]=1
    return X

def predict(model,rows):
    return ((encode(rows,model['names'])-np.asarray(model['mean']))@np.asarray(model['coefficient'])+model['intercept']).tolist()

def fold(row):
    # Identical observable A/B/cost inputs stay together. IDs never are features.
    key=json.dumps(row,sort_keys=True,separators=(',',':'))
    return int(hashlib.sha256(('policy-v2-featuregroup-fold42:'+key).encode()).hexdigest(),16)%5

def oof(rows,ids,targets,alpha):
    assert len(rows)==len(ids)==len(targets) and len(ids)==len(set(ids))
    out=np.zeros(len(ids))
    for f in range(5):
        tr=[i for i in range(len(ids)) if fold(rows[i])!=f]
        te=[i for i in range(len(ids)) if fold(rows[i])==f]
        assert tr and te
        m=fit_ridge([rows[i] for i in tr],[targets[i] for i in tr],alpha)
        values=predict(m,[rows[i] for i in te])
        for i,value in zip(te,values):out[i]=value
    return out.tolist()

def allocate(ids,scores,costs,capacity):
    """Exact 0/1 knapsack; no negative-profit item; deterministic tie handling."""
    assert type(capacity) is int and capacity>=0 and len(ids)==len(set(ids))
    states=[None]*(capacity+1);states[0]=(0.0,())
    for cid in sorted(ids):
        assert type(costs[cid]) is int and costs[cid] in (2,3,5)
        value=float(scores[cid]);cost=costs[cid]
        assert np.isfinite(value) and cost>0
        if value<=0:continue
        for b in range(capacity,cost-1,-1):
            prev=states[b-cost]
            if prev is None:continue
            cand=(prev[0]+value,prev[1]+(cid,));old=states[b]
            if old is None or cand[0]>old[0]+1e-12 or (abs(cand[0]-old[0])<=1e-12 and cand[1]<old[1]):states[b]=cand
    best=max((v[0],-b,v[1]) for b,v in enumerate(states) if v is not None)
    # Equal objective picks smallest cost; same-cost state already lexical.
    return {'case_ids':list(best[2]),'additional_cost':-best[1],'expected_utility':best[0]}

def selected_routes(ids,bought,gates,fallback):
    assert fallback in ('direct','goal_if_admitted')
    bought=set(bought);out={}
    for cid in ids:
        goal='repair_goal' if gates[cid]['repair_goal']['select_candidate'] else 'direct'
        if cid not in bought:out[cid]=goal
        elif gates[cid]['carry']['select_candidate']:out[cid]='carry'
        else:out[cid]=goal if fallback=='goal_if_admitted' else 'direct'
    return out

def raw_routes(ids,bought):
    bought=set(bought)
    return {cid:'carry' if cid in bought else 'repair_goal' for cid in ids}

def additional_severe(e,cid,first,second):
    severity=lambda r:0 if r=='direct' else int(e['labels'][cid][r]['severe_new_failure']=='observed')
    return max(0,severity(first)-severity(second))

def utility(ev,labels,pair_fn,cid,first,second):
    bounds=pair_fn(ev,labels['labels'],labels['carry_vs_goal'],cid,first,second)
    unknown=int(bounds[0]!=bounds[1])
    # Unknown is penalized in the optimization utility, never relabeled a loss.
    return sum(bounds)/2-.25*unknown-.5*additional_severe(labels,cid,first,second)

def training_targets(ids,gates,e,ev,pair_fn,fallback):
    base=selected_routes(ids,[],gates,fallback)
    alternative=selected_routes(ids,ids,gates,fallback)
    return [utility(ev,e,pair_fn,cid,alternative[cid],base[cid]) for cid in ids]

def evaluate_routes(ids,routes,e,ev,pair_fn,baselines):
    result={}
    for name,other in baselines.items():
        values={cid:pair_fn(ev,e['labels'],e['carry_vs_goal'],cid,routes[cid],other[cid]) for cid in ids}
        result[name]={**ev.count_bounds(list(values.values())),'cases':values}
    result['severe_observed']=sum(r!='direct' and e['labels'][cid][r]['severe_new_failure']=='observed' for cid,r in routes.items())
    result['severe_undetermined']=sum(r!='direct' and e['labels'][cid][r]['severe_new_failure']=='undetermined' for cid,r in routes.items())
    result['routes']=routes
    result['selection_utility_vs_goal']=sum(utility(ev,e,pair_fn,cid,routes[cid],baselines['fixed_goal'][cid]) for cid in ids)/len(ids)
    pairs=result['fixed_goal']['cases']
    result['utility_components']={
      'mean_pair_midpoint':sum(sum(x)/2 for x in pairs.values())/len(ids),
      'pair_unknown_rate':sum(x[0]!=x[1] for x in pairs.values())/len(ids),
      'additional_severe_rate_vs_goal':sum(additional_severe(e,cid,routes[cid],baselines['fixed_goal'][cid]) for cid in ids)/len(ids)}
    return result
