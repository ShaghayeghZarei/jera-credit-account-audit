"""Generate fabricated rows locally without access to any brokerage observations."""
import argparse, csv
from pathlib import Path
import numpy as np
from datetime import date,timedelta
from analysis_pipeline_FINAL import jalali
def generate(path, rows=1200):
    rng=np.random.default_rng(411)
    with path.open('x',encoding='utf-8-sig',newline='') as fh:
        writer=csv.writer(fh)
        writer.writerow(['CustomerID','Gender','Age','Education','BranchID','GuaranteeValue','DebtBalance','DateOfLastTransaction','SeasonOfLastTransaction','ValueAtRisk','ActiveCredits','Status'])
        for i in range(rows):
            days=int(rng.integers(30,680));day=date(2023,12,6)-timedelta(days=days)
            jy,jm=jalali(day);q=(jm-1)//3+1
            if i%29==0:q=1+q%4
            d=int(rng.integers(10000,500000));g=int(d*(1.9-.00125*days+rng.normal(0,.27)))
            if i%61==0:g=0
            g=max(g,0)
            writer.writerow([f'SYNTH-{i:04d}',rng.choice(['X','Y']),int(rng.integers(20,80)),rng.choice(['A','B','C']),f'DEMO-{i%30}',g,-d,day.strftime('%Y/%m/%d'),f'{jy}-Q{q}',min(0,g-d),int(rng.integers(0,10000)),'Margin' if d>g else 'Credit'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--rows',type=int,default=1200);args=p.parse_args();generate(args.path,args.rows)
