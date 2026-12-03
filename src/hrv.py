"""Thin NeuroKit2 wrappers for standard HRV metrics."""
import numpy as np
import neurokit2 as nk

def hrv_time(rr):
    ms=np.asarray(rr)*1000
    if len(ms)<3: return {}
    h=nk.hrv_time(nk.signal_period(ms, sampling_rate=1000), sampling_rate=1000, show=False)
    return {k.replace("HRV_",""):float(v) for k,v in h.iloc[0].items() if np.isscalar(v) and np.isfinite(v)}

def hrv_all(rr):
    rr=np.asarray(rr,dtype=float)
    if len(rr)<20: return {}
    peaks=np.r_[0,np.cumsum(rr)]
    out={}
    for fn in (nk.hrv_time,nk.hrv_frequency,nk.hrv_nonlinear):
        try:
            df=fn(peaks, sampling_rate=1, show=False)
            out.update({k.replace("HRV_",""):float(v) for k,v in df.iloc[0].items() if np.isscalar(v) and np.isfinite(v)})
        except (ValueError, IndexError, ZeroDivisionError): pass
    diffs=np.diff(rr)
    out['MeanHR']=float(np.mean(60/rr))
    out['SDNN']=float(np.std(rr,ddof=1)*1000)
    out['RMSSD']=float(np.sqrt(np.mean(diffs**2))*1000)
    out['pNN50']=float(np.mean(np.abs(diffs)>.05)*100)
    wanted={'MeanHR','SDNN','RMSSD','pNN50','LF','HF','LFHF','SD1','SD2','SampEn'}
    return {k:v for k,v in out.items() if k in wanted}\n