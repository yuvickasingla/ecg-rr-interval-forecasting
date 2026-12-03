import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import wilcoxon, pearsonr
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from data import DATA_DIR, OUTPUT_DIR, load_patients, split_patients, make_windows
from hrv import hrv_all
from models import ForecastModel

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data_dir',default=str(DATA_DIR)); ap.add_argument('--output_dir',default=str(OUTPUT_DIR)); ap.add_argument('--checkpoint',action='append',default=[]); ap.add_argument('--window',type=int,default=30); ap.add_argument('--horizon',type=int,default=1); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--mc_dropout',action='store_true')
    a=ap.parse_args(); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); pts=load_patients(a.data_dir); split=split_patients(pts,a.seed); test=split['test']
    rows=[]; patient_errors={}; preds_by_model={}; hrv_rows=[]; eval_window=a.window; eval_horizon=a.horizon; device='cuda' if torch.cuda.is_available() else 'cpu'
    for ck in a.checkpoint:
        saved=torch.load(ck,map_location=device,weights_only=False); cfg=saved['args']; pts=load_patients(a.data_dir,rr_source=cfg.get('rr_source','ecg')); split=split_patients(pts,a.seed); test=split['test']; run_info=json.loads(Path(ck).with_suffix('.json').read_text()) if Path(ck).with_suffix('.json').exists() else {}
        if run_info.get('splits'): test=np.asarray([next(i for i,p in enumerate(pts) if p['patient']==pid) for pid in run_info['splits']['test']])
        name=cfg['model']; eval_window=cfg['window']; eval_horizon=cfg['horizon']; norm=saved['scaler']; model=ForecastModel(name,2 if cfg['use_resp'] else 1,cfg['horizon'],quantiles=cfg['loss']=='quantile').to(device); model.load_state_dict(saved['model']); model.eval()
        x,y,meta,_,_=make_windows(pts,test,cfg['window'],cfg['horizon'],bool(cfg['use_resp']),*norm); model.eval()
        if name=='transformer' and len(x):
            with torch.no_grad(): attn=model.get_attention(x[:1].to(device)).cpu().numpy()
            fig,ax=plt.subplots(); ax.imshow(attn[0][0].mean(0),aspect='auto',cmap='viridis'); ax.set(title='Transformer attention (layer 1, mean heads)',xlabel='Input beat',ylabel='Input beat'); fig.tight_layout(); fig.savefig(out/'attention.png'); plt.close(fig)
        lo80=hi80=lo90=hi90=None
        with torch.no_grad():
            if a.mc_dropout and cfg['loss']!='quantile':
                model.train(); samples=np.stack([model(x.to(device)).cpu().numpy() for _ in range(30)]); model.eval()
                mean_pred=samples.mean(0); std_pred=samples.std(0)
                lo80=mean_pred-1.282*std_pred; hi80=mean_pred+1.282*std_pred; lo90=mean_pred-1.645*std_pred; hi90=mean_pred+1.645*std_pred
                pred=mean_pred
            else:
                model.eval(); pred=model(x.to(device)).cpu().numpy()
        quant=pred.ndim==3
        if quant:
            quant_pred=pred; lo80=quant_pred[:,:,0]; hi80=quant_pred[:,:,2]; pred=quant_pred[:,:,1]
        truth=y.numpy(); scale=norm[1]; truth=truth*scale+norm[0]; pred=pred*scale+norm[0]
        e=pred-truth
        rows.append({'model':name,'horizon':cfg['horizon'],'window':cfg['window'],'use_resp':cfg['use_resp'],'loss':cfg['loss'],'rr_source':cfg.get('rr_source','ecg'),'cv_fold':cfg.get('cv_fold',-1),'MAE_ms':np.abs(e).mean()*1000,'RMSE_ms':np.sqrt((e**2).mean())*1000,'R2':1-((e**2).sum()/((truth-truth.mean())**2).sum()),'training_seconds':run_info.get('seconds',np.nan),'parameters':saved['parameters']})
        patient_errors[name]=[float(np.mean(np.abs(e[[k for k,m in enumerate(meta) if m[0]==i]]))) for i in test]
        # Stitch first-step forecasts at each origin into a test patient's RR timeline.
        pp={}
        for i in test:
            indexes=[k for k,m in enumerate(meta) if m[0]==i]
            series=pts[i]['rr'].copy()
            for k in indexes:
                j=meta[k][1]
                if j<len(series): series[j]=pred[k,0]
            pp[i]=series
            tr_hrv=hrv_all(pts[i]['rr']); pr_hrv=hrv_all(series)
            for metric,value in tr_hrv.items():
                if metric in pr_hrv:
                    hrv_rows.append({'model':name,'patient':pts[i]['patient'],'metric':metric,'true':value,'predicted':pr_hrv[metric],'absolute_error':abs(pr_hrv[metric]-value),'relative_error_pct':abs(pr_hrv[metric]-value)/(abs(value)+1e-9)*100,'horizon':cfg['horizon'],'window':cfg['window'],'use_resp':cfg['use_resp'],'loss':cfg['loss'],'rr_source':cfg.get('rr_source','ecg'),'cv_fold':cfg.get('cv_fold',-1)})
        preds_by_model[name]=pp
        if quant or a.mc_dropout:
            lo80=lo80*scale+norm[0]; hi80=hi80*scale+norm[0]
            if lo90 is not None: lo90=lo90*scale+norm[0]; hi90=hi90*scale+norm[0]
            rows[-1].update({'coverage_80':float(((truth>=lo80)&(truth<=hi80)).mean()),'interval_width_ms':float((hi80-lo80).mean()*1000)})
            if lo90 is not None: rows[-1]['coverage_90']=float(((truth>=lo90)&(truth<=hi90)).mean())
        # HRV reconstruction uses rolling one-step predictions; multi-step uses the first forecast at each origin.
        fig,ax=plt.subplots(); ax.plot(truth[:500,0],label='actual'); ax.plot(pred[:500,0],label='forecast')
        if lo80 is not None: ax.fill_between(np.arange(min(500,len(lo80))),lo80[:500,0],hi80[:500,0],alpha=.2,label='80% interval')
        ax.legend(); ax.set_ylabel('RR (s)'); fig.savefig(out/f'{name}_forecast.png'); plt.close(fig)
        if test.size:
            i=int(test[0]); indexes=[k for k,m in enumerate(meta) if m[0]==i]; errors=np.asarray([abs(e[k,0]) for k in indexes]); threshold=errors.mean()+3*errors.std(); flagged=np.asarray([meta[k][1] for k,v in zip(indexes,errors) if v>threshold],dtype=int)
            fig,ax=plt.subplots(); ax.plot(pts[i]['rr'],lw=.8,label='RR');
            if len(flagged): ax.scatter(flagged,pts[i]['rr'][flagged],color='red',s=15,label='flagged')
            ax.set(xlabel='Beat index',ylabel='RR (s)',title='Forecast-error flags (illustration only)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'anomalies.png'); plt.close(fig)
    # Baseline summary over available test-patient sequences.
    baseline_patient={}
    for nm in ('persistence','moving_average','ARIMA'):
        errs=[]; patient_mae=[]
        for i in test:
            rr=pts[i]['rr']; local=[]
            if len(rr)<=eval_window+eval_horizon: continue
            arima=None
            if nm=='ARIMA':
                try: arima=ARIMA(rr[:eval_window],order=(1,0,0)).fit()
                except Exception: arima=None
            for j in range(eval_window,len(rr)-eval_horizon+1):
                hist=rr[j-eval_window:j]; target=rr[j:j+eval_horizon]
                if nm=='persistence': p=np.repeat(hist[-1],eval_horizon)
                elif nm=='moving_average': p=np.repeat(hist[-5:].mean(),eval_horizon)
                else:
                    try: p=arima.forecast(eval_horizon) if arima is not None else np.repeat(hist[-1],eval_horizon)
                    except Exception: p=np.repeat(hist[-1],eval_horizon)
                delta=np.asarray(p)-target; errs.extend(delta.tolist()); local.extend(np.abs(delta).tolist())
                if nm=='ARIMA' and arima is not None and j+eval_horizon-1<len(rr):
                    try: arima=arima.append([rr[j]],refit=False)
                    except Exception: arima=None
            patient_mae.append(float(np.mean(local)))
        baseline_patient[nm]=patient_mae
        rows.append({'model':nm,'horizon':eval_horizon,'MAE_ms':np.mean(np.abs(errs))*1000,'RMSE_ms':np.sqrt(np.mean(np.square(errs)))*1000,'R2':np.nan,'parameters':np.nan})
    df=pd.DataFrame(rows); df.to_csv(out/'results.csv',index=False)
    ax=df.groupby('horizon')['MAE_ms'].mean().plot.bar(title='MAE by forecast horizon'); ax.set_ylabel('MAE (ms)'); plt.tight_layout(); plt.savefig(out/'error_vs_horizon.png'); plt.close()
    if 'coverage_80' in df:
        valid=df.dropna(subset=['coverage_80'])
        if not valid.empty:
            columns=['coverage_80']+(['coverage_90'] if 'coverage_90' in valid else [])
            ax=valid.set_index('model')[columns].plot.bar(title='Prediction interval coverage'); ax.axhline(.8,color='C0',linestyle='--')
            if 'coverage_90' in columns: ax.axhline(.9,color='C1',linestyle=':')
            plt.tight_layout(); plt.savefig(out/'calibration.png'); plt.close()
    tests=[]
    comparisons={**baseline_patient}
    comparisons.update(patient_errors)
    for i,left in enumerate(comparisons):
        for right in list(comparisons)[i+1:]:
            try: _,p=wilcoxon(comparisons[left],comparisons[right]); tests.append({'model_a':left,'model_b':right,'p_value':p})
            except (ValueError,IndexError): pass
    pd.DataFrame(tests).to_csv(out/'pvalues.csv',index=False)
    hd=pd.DataFrame(hrv_rows); hd.to_csv(out/'hrv_metrics.csv',index=False)
    if not hd.empty:
        group_keys=['model','horizon','window','use_resp','loss','rr_source','cv_fold','metric']
        summary=hd.groupby(group_keys).agg(absolute_error=('absolute_error','mean'),relative_error_pct=('relative_error_pct','mean'),pearson_r=('true',lambda x: np.nan)).reset_index()
        correlations=[]
        for (m,h,w,r,l,s,f,k),g in hd.groupby(['model','horizon','window','use_resp','loss','rr_source','cv_fold','metric']):
            try: corr=pearsonr(g.true,g.predicted).statistic if len(g)>1 else np.nan
            except ValueError: corr=np.nan
            correlations.append((m,h,w,r,l,s,f,k,corr))
        summary['pearson_r']=[next((v for m,h,w,r,l,s,f,k,v in correlations if (m,h,w,r,l,s,f,k)==(row.model,row.horizon,row.window,row.use_resp,row.loss,row.rr_source,row.cv_fold,row.metric)),np.nan) for row in summary.itertuples()]
        summary.to_csv(out/'hrv_summary.csv',index=False)
        hrv_wide=summary.pivot_table(index=['model','horizon','window','use_resp','loss','rr_source','cv_fold'],columns='metric',values='absolute_error').reset_index()
        hrv_wide.columns=[f'{c}_HRV_abs_error' if c not in ('model','horizon','window','use_resp','loss','rr_source','cv_fold') else c for c in hrv_wide.columns]
        df=df.merge(hrv_wide,on=['model','horizon','window','use_resp','loss','rr_source','cv_fold'],how='left')
        for metric,g in hd.groupby('metric'):
            fig,ax=plt.subplots(); ax.scatter(g.true,g.predicted,s=18); lo=min(g.true.min(),g.predicted.min()); hi=max(g.true.max(),g.predicted.max()); ax.plot([lo,hi],[lo,hi],'k--',lw=1); ax.set(xlabel='True',ylabel='Forecast-derived',title=f'{metric}: true vs forecast'); fig.tight_layout(); fig.savefig(out/f'hrv_scatter_{metric}.png'); plt.close(fig)
        (summary.pivot_table(index='metric',columns='model',values='absolute_error').plot.bar(title='HRV absolute error by model')).set_ylabel('Absolute error'); plt.tight_layout(); plt.savefig(out/'hrv_error_bar.png'); plt.close()
    df.to_csv(out/'results.csv',index=False)
    print(df.to_string(index=False)); print('Wrote results.csv, HRV tables/plots, pvalues.csv, forecast and anomaly plots.')
if __name__=='__main__': main()
