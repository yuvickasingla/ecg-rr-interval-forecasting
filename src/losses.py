import torch
import torch.nn.functional as F

def pinball_loss(pred, target, taus=(.1,.5,.9)):
    q=torch.as_tensor(taus,device=pred.device,dtype=pred.dtype).view(1,1,-1)
    e=target.unsqueeze(-1)-pred
    return torch.maximum(q*e,(q-1)*e).mean()

def forecast_loss(pred,target,kind="mse",weight=.1):
    if kind=="quantile": return pinball_loss(pred,target)
    base=F.mse_loss(pred,target) if kind=="mse" else F.smooth_l1_loss(pred,target)
    if kind!="hrv" or target.shape[1]<5: return base
    # H=1 has no within-forecast variability, so the HRV term starts at H>=5.
    sd=(pred.std(1,unbiased=False)-target.std(1,unbiased=False)).abs().mean()
    rm=(torch.diff(pred,dim=1).square().mean(1).sqrt()-torch.diff(target,dim=1).square().mean(1).sqrt()).abs().mean()
    return base+weight*(sd+rm)
