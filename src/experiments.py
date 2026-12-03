"""Small reproducible experiment runner; each mode writes a CSV and PNG."""
import argparse, subprocess, sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--experiment',choices=['respiration','loss','window','horizon','ppg','cv','all'],default='all'); ap.add_argument('--output_dir',default='outputs'); ap.add_argument('--epochs',type=int,default=12); ap.add_argument('--data_dir',default='data/bidmc'); ap.add_argument('--cv_horizon',type=int,default=1,help='Forecast horizon used by the five-fold CV experiment.'); a=ap.parse_args()
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    grid={'respiration':[(m,1,30,1,'mse') for m in ('lstm','gru','transformer')]+[(m,1,30,0,'mse') for m in ('lstm','gru','transformer')], 'loss':[(m,5,30,0,l) for m in ('lstm','gru','transformer') for l in ('mse','hrv')], 'window':[(m,1,w,0,'mse') for m in ('lstm','gru','transformer') for w in (10,20,30,60)], 'horizon':[(m,h,30,0,'mse') for m in ('lstm','gru','transformer') for h in (1,5,10)], 'ppg':[(m,1,30,0,'mse') for m in ('lstm',)], 'cv':[(m,a.cv_horizon,30,0,'mse') for m in ('lstm','gru','transformer')]}
    modes=list(grid) if a.experiment=='all' else [a.experiment]
    for mode in modes:
        rows=[]; checkpoints=[]
        for model,h,w,resp,loss in grid[mode]:
            for fold in range(5) if mode=='cv' else [None]:
                cmd=[sys.executable,'src/train.py','--model',model,'--horizon',str(h),'--window',str(w),'--use_resp',str(resp),'--loss',loss,'--epochs',str(a.epochs),'--data_dir',a.data_dir,'--output_dir',str(out)]
                if mode=='ppg': cmd.extend(['--rr_source','ppg'])
                if fold is not None: cmd.extend(['--cv_fold',str(fold)])
                subprocess.run(cmd,check=True)
                suffix=f'_fold{fold}' if fold is not None else ''
                checkpoints.append(out/f'{model}_h{h}_w{w}_resp{resp}_{"ppg" if mode=="ppg" else "ecg"}_{loss}{suffix}.pt')
                rows.append({'model':model,'horizon':h,'window':w,'use_resp':resp,'loss':loss,'rr_source':'ppg' if mode=='ppg' else 'ecg','fold':fold if fold is not None else -1,'note':'Respiratory sinus arrhythmia motivates respiratory input.' if mode=='respiration' else 'Five patient-wise folds.' if mode=='cv' else 'Pulse intervals are derived from PPG peaks.' if mode=='ppg' else 'Exploratory setting.'})
        df=pd.DataFrame(rows)
        if mode=='cv':
            cmd=[sys.executable,'src/evaluate.py','--data_dir',a.data_dir,'--output_dir',str(out)]
            for ck in checkpoints: cmd.extend(['--checkpoint',str(ck)])
            subprocess.run(cmd,check=True); metrics=pd.read_csv(out/'results.csv'); metrics=metrics[metrics.model.isin(['lstm','gru','transformer'])]
            cv=metrics.groupby('model')[['MAE_ms','RMSE_ms','R2']].agg(['mean','std']); cv.columns=['_'.join(c) for c in cv.columns]; cv.to_csv(out/'cv_ablation.csv'); df=cv.reset_index()
        else:
            cmd=[sys.executable,'src/evaluate.py','--data_dir',a.data_dir,'--output_dir',str(out)]
            for ck in checkpoints: cmd.extend(['--checkpoint',str(ck)])
            subprocess.run(cmd,check=True)
            metrics=pd.read_csv(out/'results.csv'); metrics=metrics[metrics.model.isin(['lstm','gru','transformer'])]
            keys=['model','horizon','window','use_resp','loss','rr_source','cv_fold']
            df=df.rename(columns={'fold':'cv_fold'}).merge(metrics[keys+['MAE_ms','RMSE_ms','R2','training_seconds','parameters']],on=keys,how='left')
            hrv=pd.read_csv(out/'hrv_summary.csv'); hrv=hrv[hrv.metric.isin(['HF','RMSSD'])]
            wide=hrv.pivot_table(index=keys,columns='metric',values='absolute_error').reset_index().rename(columns={'HF':'HF_error','RMSSD':'RMSSD_error'})
            df=df.merge(wide,on=keys,how='left'); df.to_csv(out/f'{mode}_ablation.csv',index=False)
        if 'MAE_ms' in df:
            ax=df.set_index('model')['MAE_ms'].plot.bar(title=f'{mode} test MAE'); ax.set_ylabel('MAE (ms)')
        else:
            ax=df.groupby('model').size().plot.bar(title=f'{mode} experiment runs'); ax.set_ylabel('Runs')
        plt.tight_layout(); plt.savefig(out/f'{mode}_ablation.png'); plt.close()
if __name__=='__main__': main()
