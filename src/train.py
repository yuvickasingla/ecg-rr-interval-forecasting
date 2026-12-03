import argparse, json, random, time
from pathlib import Path
import numpy as np, torch
from torch import nn
import matplotlib.pyplot as plt
from data import DATA_DIR, OUTPUT_DIR, load_patients, get_loaders, seed_all
from data import patient_folds
from sklearn.model_selection import train_test_split
from models import ForecastModel, count_parameters
from losses import forecast_loss

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',choices=['lstm','gru','transformer'],default='lstm'); ap.add_argument('--horizon',type=int,default=1); ap.add_argument('--window',type=int,default=30); ap.add_argument('--use_resp',type=int,default=0); ap.add_argument('--rr_source',choices=['ecg','ppg'],default='ecg'); ap.add_argument('--cv_fold',type=int,default=-1); ap.add_argument('--loss',choices=['mse','hrv','quantile'],default='mse'); ap.add_argument('--epochs',type=int,default=100); ap.add_argument('--batch_size',type=int,default=128); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--data_dir',default=str(DATA_DIR)); ap.add_argument('--output_dir',default=str(OUTPUT_DIR)); ap.add_argument('--limit_patients',type=int,default=0); ap.add_argument('--patience',type=int,default=12)
    a=ap.parse_args(); seed_all(a.seed); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    patients=load_patients(a.data_dir,bool(a.use_resp),a.limit_patients or None,a.rr_source)
    split_override=None
    if a.cv_fold>=0:
        train_idx,test_idx=patient_folds(patients,5,a.seed)[a.cv_fold]
        train_idx,val_idx=train_test_split(train_idx,test_size=.15,random_state=a.seed)
        split_override={'train':train_idx,'val':val_idx,'test':test_idx}
    loaders,scaler,raw,splits=get_loaders(patients,a.window,a.horizon,bool(a.use_resp),a.batch_size,a.seed,split_indices=split_override)
    q=a.loss=='quantile'; model=ForecastModel(a.model,2 if a.use_resp else 1,a.horizon,quantiles=q)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model.to(dev)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=4,factor=.5)
    amp=dev.type=='cuda'; scaler_amp=torch.amp.GradScaler('cuda',enabled=amp); best=float('inf'); stale=0; history={'train':[],'val':[]}; start=time.time()
    run=f"{a.model}_h{a.horizon}_w{a.window}_resp{a.use_resp}_{a.rr_source}_{a.loss}"+(f"_fold{a.cv_fold}" if a.cv_fold>=0 else '')
    for epoch in range(a.epochs):
        model.train(); tr=[]
        for x,y in loaders['train']:
            x,y=x.to(dev),y.to(dev); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type,enabled=amp): pred=model(x); loss=forecast_loss(pred,y,a.loss)
            scaler_amp.scale(loss).backward(); scaler_amp.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),1.); scaler_amp.step(opt); scaler_amp.update(); tr.append(loss.item())
        model.eval(); va=[]
        with torch.no_grad():
            for x,y in loaders['val']:
                x,y=x.to(dev),y.to(dev)
                with torch.autocast(device_type=dev.type,enabled=amp): va.append(forecast_loss(model(x),y,a.loss).item())
        tv=float(np.mean(tr)); vv=float(np.mean(va)); history['train'].append(tv); history['val'].append(vv); sched.step(vv)
        if vv<best:
            best=vv; stale=0; torch.save({'model':model.cpu().state_dict(),'args':vars(a),'scaler':scaler,'parameters':count_parameters(model)},out/f'{run}.pt'); model.to(dev)
        else: stale+=1
        if stale>=a.patience: break
    elapsed=time.time()-start
    pd={'run':run,'seconds':elapsed,'parameters':count_parameters(model),'scaler':scaler,'splits':{k:[patients[i]['patient'] for i in v] for k,v in splits.items()}}
    (out/f'{run}.json').write_text(json.dumps(pd,indent=2))
    plt.plot(history['train'],label='train'); plt.plot(history['val'],label='validation'); plt.legend(); plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.tight_layout(); plt.savefig(out/f'{run}_loss.png'); plt.close()
    print(f'{run}: {elapsed:.1f}s, {count_parameters(model):,} parameters, scaler={scaler}, device={dev}')
if __name__=='__main__': main()
