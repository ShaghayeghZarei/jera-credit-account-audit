"""Accounting diagnostics using the completed R3 run and its saved scores.

No old predictions or previously selected parameters enter this analysis.
Only aggregate tables are written. Raw records remain in the supplied CSV.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse, hashlib, json, sys
from pathlib import Path
from decimal import Decimal as D
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score as AP, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from scipy.stats import binomtest
import analysis_pipeline_FINAL as src
KEYS = ('logistic_baseline', 'rf_ga', 'hgb_ga')
B = 'B_without_collateral_debt'

def amt_audit(path,df,y,tr,te):
    rows=pd.read_csv(path,dtype=str,keep_default_na=False)
    g=list(map(D,rows.GuaranteeValue)); debt=[-D(x) for x in rows.DebtBalance]
    if min(g)<0 or min(debt)<=0:raise ValueError('Check collateral signs and nonzero negative balances.')
    deficit=[max(d-v,D(0)) for d,v in zip(debt,g)]
    dist=[D(x)+r for x,r in zip(rows.ValueAtRisk,deficit)]
    a=np.array([float(i) for i in deficit])
    gap=np.array([d>v for d,v in zip(debt,g)])
    equal=np.array([d==v for d,v in zip(debt,g)])
    high=np.array([10*d>11*v for d,v in zip(debt,g)])
    boundary=np.array([10*d==11*v for d,v in zip(debt,g)])
    zero=np.array([v==0 for v in g])
    exact=np.array([v==0 for v in dist])
    tiny=np.array([0<abs(v)<=1 for v in dist])
    res=[src.jalali(ts) for ts in df.TransactionDate]
    yr,q=zip(*[(j,(m-1)//3+1) for j,m in res])
    actual=df.SeasonOfLastTransaction.str.extract(r'^(\d+)-Q([1-4])$').astype(int).to_numpy()
    season=(np.array(q)!=actual[:,1])
    summary=[]
    for label,idx in [('all',np.arange(len(df))),('training',tr),('test',te)]:
        def n(b):return int(np.sum(b[idx]))
        summary.append(dict(sample=label,records=len(idx),margin=n(y),status_mismatch=n(gap!=y),
             debt_equal_collateral=n(equal),debt_ge_collateral=n(equal|gap),debt_gt_110pct=n(high),exact_110pct=n(boundary),
             deficit_within_10pct=n(gap & ~high),zero_collateral=n(zero),zero_and_gt_110pct=n(zero & high),
             positive_and_gt_110pct=n(~zero & high),var_exact=n(exact),var_nonzero_within_one=n(tiny),
             var_beyond_one=n(~(exact|tiny)),season_disagree=n(season),winter_coded_q3=n((np.array(q)==4)&(actual[:,1]==3)),
             year_disagree=n(np.array(yr)!=actual[:,0]),season_disagree_margin=n(season&(y==1)),
             sum_deficit_IRR=str(sum(deficit[i] for i in idx)),
             top10_share=np.sort(a[idx])[-10:].sum()/a[idx].sum()))
    breakdown=[]
    for name,part in [('all',gap),('zero',zero),('positive',gap & ~zero),('0_to_10pct',gap & ~high),('gt_10pct_positive',~zero & high)]:
        if part.sum():
            breakdown.append(dict(group=name,n=int(part.sum()),count_share=part.sum()/gap.sum(),
                amount_share=a[part].sum()/a.sum(),deficit_IRR=str(sum(r for r,z in zip(deficit,part) if z)),
                median_deficit_IRR=np.median(a[part])))
    return summary,breakdown,a,high,zero,season

def capacity(score,k):
    cut=np.sort(score)[-k]
    above=score>cut
    tied=score==cut
    w=above.astype(float)+(k-int(above.sum()))/int(tied.sum())*tied
    assert np.isclose(w.sum(),k)
    return w, int(tied.sum())

def amount_share(w,a):
    return float(w@a/a.sum()) if a.sum()>0 else np.nan

def capacity_rows(name,p,y,a):
    out=[]
    for pct in [1,2,3,5,10]:
        k=int(np.floor(len(y)*pct/100+.5))
        w,nt=capacity(p,k)
        row=dict(model=name,percent=pct,k=k,tied_at_boundary=nt,covered_margin=w@y,count_share=w@y/y.sum(),
                 amount_share=amount_share(w,a),missed_amount_share=1-amount_share(w,a))
        for top in [1,5,10]:
            reduced=a.copy()
            reduced[np.argsort(-a,kind='stable')[:top]]=0
            row['amount_share_excl_top'+str(top)]=amount_share(w,reduced)
        out.append(row)
    return out

def measure(name,y,p,t,amount,high,zero,season):
    pred=p>=t
    tp=int(pred@y.astype(float)); fp=int(pred.sum()-tp);fn=int(y.sum()-tp)
    return dict(model=name,threshold=t,AP=AP(y,p),F1=f1_score(y,pred),flagged=int(pred.sum()),TP=tp,FP=fp,FN=fn,TN=len(y)-tp-fp-fn,
        count_share=tp/y.sum(),amount_share=amount_share(pred,amount),
        missed_amount_IRR=round(amount[~pred].sum(),2),identified_zero=int((pred&zero).sum()),
        identified_positive=int((pred&~zero&(y==1)).sum()),identified_mild=int((pred&~high&(y==1)).sum()),
        errors_with_season_mismatch=int(((pred!=y)&season).sum()))

def branch_checks(train,yt,seed=2026):
    groups=train.BranchID.to_numpy()
    folds={'ordinary':src.make_cv(yt,seed),
           'held_out_branches':list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed).split(train,yt,groups))}
    specs={'B_no_branch':(['Age','DaysSinceLastRecordedTransaction'],['Gender','Education']),
           'C_no_branch':(['Age'],['Gender','Education']),
           'recency_only':(['DaysSinceLastRecordedTransaction'],[])}
    output=[]
    for kind,split in folds.items():
        seen=np.zeros(len(train),int)
        for t,v in split:
            seen[v]+=1
            if kind=='held_out_branches': assert not set(groups[t])&set(groups[v])
            assert len(np.unique(yt[v]))==2
        assert np.all(seen==1)
        for family in ['logistic','hgb']:
            for key,(numeric,cat) in specs.items():
                scores,_=src._ablation_job(key,family,numeric,cat,train,yt,split)
                for j,((t,v),ap) in enumerate(zip(split,scores)):
                    output.append(dict(scheme=kind,model=family,inputs=key,fold=j+1,valid_n=len(v),margin=int(yt[v].sum()),
                        prevalence=yt[v].mean(),branches=len(set(groups[v])),overlap_branches=len(set(groups[t])&set(groups[v])),AP=ap))
    tab=pd.DataFrame(output)
    ag=tab.groupby(['scheme','model','inputs']).AP.agg(['mean','min','max','std']).reset_index()
    return tab,ag

def integrated_sensitivity(train,yt,season):
    # Refit on the same initial training sample after setting aside calendar disagreements.
    rows=[]
    for group,mask in [('all',np.ones(len(yt),dtype=bool)),('calendar_consistent',~season)]:
        sub=train.loc[mask].reset_index(drop=True);y=yt[mask];folds=src.make_cv(y)
        for label,spec in src.FEATURE_SPECS.items():
            for fam in ['logistic','hgb']:
                aps,_=src._ablation_job(label,fam,spec['numeric'],spec['categorical'],sub,y,folds)
                rows.append(dict(subset=group,inputs=label,model=fam,n=len(y),margin=int(y.sum()),prevalence=y.mean(),mean_AP=np.mean(aps),sd_AP=np.std(aps,ddof=1)))
    return rows

def sensitivity_ci(scores,y,a,draws=2000):
    # Re-rank held-out customers within each stratified paired resample at fixed capacity.
    # An equal share is assigned at tied boundaries. No new fitting or threshold choice.
    idx=src.stratified_bootstrap_indices(y,draws,71026)
    rows=[]
    for pct in [1,5,10]:
        k=int(np.floor(len(y)*pct/100+.5))
        boots={}
        for key,(p,_) in scores.items():
            values=[]
            for sample in idx:
                w,_=capacity(p[sample],k)
                values.append(amount_share(w,a[sample]))
            boots[key]=np.asarray(values)
        for key in ['rf_ga','hgb_ga']:
            delta=boots[key]-boots['logistic_baseline']
            low,high=np.quantile(delta,[.025,.975])
            ref=amount_share(capacity(scores['logistic_baseline'][0],k)[0],a)
            v=amount_share(capacity(scores[key][0],k)[0],a)
            rows.append(dict(percent=pct,k=k,model=key,reference='logistic_baseline',delta=v-ref,lower95=low,upper95=high))
    return rows

def main(data, results, output, training_only=False):
    df = src.load_data(data)
    if df.isna().any().any() or not df.CustomerID.is_unique:
        raise ValueError('Expected complete observations and one row per customer')
    src.add_recency(df, [])
    y = (df.Status == 'Margin').to_numpy().astype(int)
    tr, te = train_test_split(np.arange(len(y)), test_size=src.TEST_SIZE,
                             random_state=src.SEED, stratify=y)
    train = df.iloc[tr].copy().reset_index(drop=True)
    test = df.iloc[te].copy().reset_index(drop=True)
    yt, ye = y[tr], y[te]
    output.mkdir(exist_ok=True, parents=True)
    def write(name, rows):
        pd.DataFrame(rows).to_csv(output/(name+'.csv'), encoding='utf-8-sig', index=False)
    meta = dict(analysis_version=src.ANALYSIS_VERSION, python=sys.version.split()[0],
                sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__,
                seed=src.SEED, snapshot=str(src.SNAPSHOT_DATE.date()),
                extraction=str(src.EXTRACTION_REFERENCE_DATE.date()),
                data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                script_sha256=src.file_sha256(Path(__file__)),
                pipeline_sha256=src.file_sha256(Path(src.__file__)),
                n_branches=int(df.BranchID.nunique()),
                training_branches=int(train.BranchID.nunique()),
                training_only=training_only)
    sm, cat, amt, hi, zero, season = amt_audit(data, df, y, tr, te)
    write('audit', sm)
    write('deficit', cat)
    write('calendar_sensitivity', integrated_sensitivity(train, yt, season[tr]))
    folds, agg = branch_checks(train, yt)
    write('validation', folds)
    write('validation_summary', agg)
    if not training_only:
        manifest = json.loads((results/'run_manifest.json').read_text(encoding='utf-8-sig'))
        if manifest['analysis_version'] != src.ANALYSIS_VERSION:
            raise ValueError('Analysis version differs from the completed main run')
        if manifest['data_sha256'] != meta['data_sha256']:
            raise ValueError('Input CSV differs from completed main run')
        if manifest.get('snapshot_date') != meta['snapshot']:
            raise ValueError('Snapshot definition differs from main run')
        z = np.load(results/('predictions_'+B+'.npz'), allow_pickle=False)
        if not (np.array_equal(z['y_test'], ye) and np.array_equal(z['y_train'], yt)):
            raise ValueError('Saved predictions do not match partition labels')
        scores = {}
        for key in KEYS:
            p = z[key+'__runs'].reshape(-1)
            threshold = float(z[key+'__threshold'].item())
            oof = z[key+'__oof'].reshape(-1)
            if len(p) != len(te) or len(oof) != len(tr) or not np.isfinite(p).all():
                raise ValueError('Prediction lengths or values are invalid')
            if not np.isclose(src.f1_optimal_threshold(yt, oof), threshold, atol=1e-12, rtol=0):
                raise ValueError('Threshold is not the selected training-OOF threshold')
            scores[key] = (p, threshold)
        amount = amt[te]
        measures, capacities = [], []
        for key, (p, threshold) in scores.items():
            measures.append(measure(key, ye, p, threshold, amount, hi[te], zero[te], season[te]))
            capacities.extend(capacity_rows(key, p, ye, amount))
        capacities.extend(capacity_rows('days_descending', test.DaysSinceLastRecordedTransaction.to_numpy(), ye, amount))
        capacities.extend(capacity_rows('deficit_visible_benchmark', amount, ye, amount))
        write('performance', measures)
        write('capacity', capacities)
        write('capacity_uncertainty', sensitivity_ci(scores, ye, amount, 2000))
        boot = src.stratified_bootstrap_indices(ye, 2000, src.SEED + 900)
        models = {}
        for key, (p, threshold) in scores.items():
            run = p.reshape(1, -1)
            limits = np.array([threshold])
            models[key] = dict(runs=run, thresholds=limits,
                               boot=src.bootstrap_metric_matrix(ye, run, limits, boot))
        # Two comparisons for each metric, with Holm adjustment within that
        # metric family. This focused family is fixed for the R3 question.
        pairs = [(key, models[key], 'logistic_baseline', models['logistic_baseline'])
                 for key in ('rf_ga', 'hgb_ga')]
        write('complex_vs_logistic', src.paired_tests(B, pairs, ye))
    (output/'environment.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('Accounting checks finished. No row outputs written.', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--training-only', action='store_true',
                        help='Compute arithmetic and training sensitivity while main run is ongoing')
    main(**vars(parser.parse_args()))
