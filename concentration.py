"""Recompute the aggregate, fixed-list Table 6 diagnostics from a locally completed run."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from accounting_checks import capacity,amount_share,B,amt_audit
import analysis_pipeline_FINAL as src

def main(data,results):
    manifest=json.loads((results/'run_manifest.json').read_text(encoding='utf-8-sig'))
    if hashlib.sha256(data.read_bytes()).hexdigest()!=manifest['data_sha256']:
        raise ValueError('Input and run mismatch')
    df=src.load_data(data)
    src.add_recency(df,[])
    y=(df.Status=='Margin').to_numpy().astype(int)
    tr,te=train_test_split(np.arange(len(y)),test_size=src.TEST_SIZE,random_state=src.SEED,stratify=y)
    a=amt_audit(data,df,y,tr,te)[2][te]
    top=np.argsort(-a,kind='stable')
    if len(a)<=10 or a[top[9]]<=0 or any(a[top[j-1]]==a[top[j]] for j in (1,5,10)):
        raise ValueError('Top shortfalls are not uniquely separated at the required cutoffs')
    scores=np.load(results/('predictions_'+B+'.npz'),allow_pickle=False)
    np.testing.assert_array_equal(scores['y_test'],y[te])
    rows=[]
    for row in pd.read_csv(results/'accounting/capacity.csv').itertuples():
        if row.model=='days_descending':
            p=df.DaysSinceLastRecordedTransaction.to_numpy()[te]
        elif row.model=='deficit_visible_benchmark':
            p=a
        else:
            p=scores[row.model+'__runs'].flatten()
        k=(len(te)*row.percent+50)//100
        if k!=row.k: raise ValueError('Inconsistent capacity')
        w=capacity(p,k)[0]
        np.testing.assert_allclose(w@y[te],row.covered_margin)
        rec=dict(method=row.model,capacity_pct=row.percent,k=k,covered_margin=w@y[te],
                 top10_selected_weight=w[top[:10]].sum(),top10_share_pct=100*a[top[:10]].sum()/a.sum())
        for j in (0,1,5,10):
            reduced=a.copy()
            reduced[top[:j]]=0
            name='amount_share'+(f'_excl_top{j}' if j else '')
            share=amount_share(w,reduced)
            np.testing.assert_allclose(share,getattr(row,name),atol=1e-12,rtol=0)
            rec[name+'_pct']=100*share
        rows.append(rec)
    pd.DataFrame(rows).to_csv(results/'accounting/concentration.csv',index=False)
    print('Fixed-list checks passed:',len(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('--data','--results'):p.add_argument(name,type=Path,required=True)
    main(**vars(p.parse_args()))
