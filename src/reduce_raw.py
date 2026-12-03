"""Stage 1 of data preparation: one raw NASA .mat run -> compact per-waveform summaries (npz).

Usage:  python src/reduce_raw.py <path/to/Test_X_run_Y.mat> reduced/
        (run once per .mat file in MOSFET_Thermal_Overstress_Aging_v0; 106 files, about 8 GB)
The on-window is found from gateSignalVoltage (the PWM command). Samples within 25 points of an edge are dropped.

T columns: 0 timeEpoch(days) 1 switching(0/1) 2 n_on 3 Vds_on 4 Id_on 5 Vgs_on 6 Vds_off 7 Id_off
           8 Vds_on_early 9 Vds_on_late 10 Id_on_early 11 Id_on_late 12 gate_signal_swing 13 dt 14 n_samples 15 duty
S columns: timeEpoch supplyVoltage packageTemperature drainSourceVoltage drainCurrent flangeTemperature
P columns: timeEpoch lowTemp highTemp shutdownTemp gateVoltage supplyVoltage switchingFrequency dutyCycle gateState
"""
import sys,os,time,numpy as np,scipy.io as sio
EDGE=25
def summarize(d):
    gs=np.asarray(d['gateSignalVoltage'],float).ravel(); g=np.asarray(d['gateSourceVoltage'],float).ravel()
    v=np.asarray(d['drainSourceVoltage'],float).ravel(); c=np.asarray(d['drainCurrent'],float).ravel()
    n=min(len(gs),len(g),len(v),len(c)); gs,g,v,c=gs[:n],g[:n],v[:n],c[:n]
    r=np.full(16,np.nan); r[13]=float(np.asarray(d['dt']).ravel()[0]); r[14]=n
    swing=gs.max()-gs.min(); r[12]=swing
    if swing<5:
        r[1]=0; r[2]=0; r[6]=np.median(v); r[7]=np.median(c); return r
    on=gs>(gs.max()+gs.min())/2; r[1]=1; r[15]=on.mean()
    edges=np.flatnonzero(np.diff(on.astype(np.int8))!=0)+1
    keep=np.ones(n,bool)
    for e in edges: keep[max(0,e-EDGE):min(n,e+EDGE)]=False
    a=on&keep; b=(~on)&keep; r[2]=a.sum()
    if a.sum()>=20:
        r[3]=np.median(v[a]); r[4]=np.median(c[a]); r[5]=np.median(g[a])
        # longest contiguous ON run -> early / late thirds (self-heating inside the pulse)
        idx=np.flatnonzero(a); br=np.flatnonzero(np.diff(idx)>1); st=np.r_[0,br+1]; en=np.r_[br,len(idx)-1]
        k=np.argmax(en-st); run=idx[st[k]:en[k]+1]
        if len(run)>=60:
            t=len(run)//3; r[8]=np.median(v[run[:t]]); r[9]=np.median(v[run[-t:]]); r[10]=np.median(c[run[:t]]); r[11]=np.median(c[run[-t:]])
    if b.sum()>=20: r[6]=np.median(v[b]); r[7]=np.median(c[b])
    return r
def run(f,outdir):
    t0=time.time(); name=os.path.basename(f)[:-4].replace(' ','_'); op=os.path.join(outdir,name+'.npz')
    if os.path.exists(op): return 'skip '+name
    m=sio.loadmat(f,simplify_cells=True)['measurement']
    L=lambda x: x if isinstance(x,(list,np.ndarray)) else [x]
    tr=L(m.get('transient',[])); ss=L(m.get('steadyState',[])); pc=L(m.get('pwmTempControllerState',[]))
    T=np.full((len(tr),16),np.nan)
    for i,e in enumerate(tr):
        try: T[i]=summarize(e['timeDomain']); T[i,0]=float(e['timeEpoch'])
        except Exception: pass
    S=np.full((len(ss),6),np.nan)
    for i,e in enumerate(ss):
        try:
            d=e['timeDomain']; S[i]=[float(e['timeEpoch']),float(d['supplyVoltage']),float(d['packageTemperature']),float(d['drainSourceVoltage']),float(d['drainCurrent']),float(d['flangeTemperature'])]
        except Exception: pass
    keys=['lowTemp','highTemp','shutdownTemp','gateVoltage','supplyVoltage','switchingFrequency','dutyCycle','gateState']
    P=np.full((len(pc),9),np.nan)
    for i,e in enumerate(pc):
        try: P[i]=[float(e['timeEpoch'])]+[float(e[k]) for k in keys]
        except Exception: pass
    tmp=op+'.tmp.npz'; np.savez_compressed(tmp,T=T,S=S,P=P); os.replace(tmp,op)
    return f'ok {name} tr={len(tr)} ss={len(ss)} pc={len(pc)} {time.time()-t0:.0f}s'
if __name__=='__main__':
    try: print(run(sys.argv[1],sys.argv[2]),flush=True)
    except Exception as ex: print('ERR',sys.argv[1],repr(ex)[:200],flush=True)
