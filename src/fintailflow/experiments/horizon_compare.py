"""Paired test of one-day forecasting versus rolling five-day planning.

All methods are scored only on the next realized trading day. H=5 models use
their first-day marginal for that score; later days are used only for planning
and the rolling-plan diagnostics.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from ..data import load_ff10
from ..models import VectorField, sample_euler

def crps(samples, obs):
    x=np.sort(samples,axis=0); n=len(x); w=2*np.arange(1,n+1)-n-1
    return float(np.mean(np.mean(np.abs(samples-obs),axis=0)-np.sum(w[:,None]*x,axis=0)/(n*n)))

def load_model(path, assets):
    ck=torch.load(path,map_location="cpu",weights_only=True); L=int(ck["L"]); H=int(ck.get("horizon",1)); m=VectorField(L*assets,assets*H,encoder=ck.get("encoder","mlp"),window=L,assets=assets); m.load_state_dict(ck["model"]); m.eval(); return ck,m,H

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="data/ff10_daily.csv"); ap.add_argument("--h1-checkpoint",default="artifacts/ablation_tcn.pt"); ap.add_argument("--h5-checkpoint",default="artifacts/market_tcn_h5_clean.pt"); ap.add_argument("--scenarios",type=int,default=500); ap.add_argument("--max-days",type=int,default=100); ap.add_argument("--seed",type=int,default=20261123); ap.add_argument("--out",default="artifacts/horizon_comparison_clean.csv"); args=ap.parse_args()
    torch.manual_seed(args.seed); rng=np.random.default_rng(args.seed); frame=load_ff10(Path(args.data)); cols=[c for c in frame.columns if c!="date"]; raw=frame[cols].to_numpy(np.float32); assets=len(cols); ck1,m1,H1=load_model(args.h1_checkpoint,assets); ck5,m5,H5=load_model(args.h5_checkpoint,assets); mean,scale=ck5["mu"].numpy(),ck5["sd"].numpy(); z=(raw-mean)/scale; start=max(int(ck5["val_end"]),int(ck1["val_end"]),250); end=min(len(raw),start+args.max_days) if args.max_days else len(raw); rows=[]
    for i in range(start,end):
        history=raw[i-250:i]; obs=raw[i]; c1=torch.from_numpy(z[i-int(ck1["L"]):i]); c5=torch.from_numpy(z[i-int(ck5["L"]):i]); s1=sample_euler(m1,c1,args.scenarios,assets=assets).numpy()*scale+mean; s5=sample_euler(m5,c5,args.scenarios,assets=assets*H5).numpy().reshape(args.scenarios,H5,assets)*scale+mean; hm=history.mean(0); cov=np.cov(history,rowvar=False)+np.eye(assets)*1e-8; sg=rng.multivariate_normal(hm,cov,args.scenarios); se=rng.multivariate_normal(hm,.94*np.cov(history,rowvar=False)+.06*cov,args.scenarios)
        methods={"Daily H1 Conditional Flow":s1,"Rolling H5 Conditional Flow (day 1 marginal)":s5[:,0],"Historical Simulation":history[rng.integers(0,len(history),args.scenarios)],"Rolling Gaussian":sg,"EWMA Gaussian":se}
        for name,s in methods.items():
            q=float(np.quantile(s.mean(1),.05)); rows.append({"date":frame.date.iloc[i].date().isoformat(),"index":i,"method":name,"energy_score":float(np.mean(np.linalg.norm(s-obs[None],axis=1))-.5*np.mean(np.linalg.norm(s[::2]-s[1::2],axis=1))),"mean_crps":crps(s,obs),"var_violation":float(obs.mean()<q),"var_quantile_loss":float((.05-(obs.mean()<q))*(obs.mean()-q))})
    out=Path(args.out); result=pd.DataFrame(rows); result.to_csv(out,index=False); summary=result.groupby("method",as_index=False).agg(days=("index","count"),energy_score=("energy_score","mean"),mean_crps=("mean_crps","mean"),var_violation_rate=("var_violation","mean"),var_quantile_loss=("var_quantile_loss","mean")); summary.to_csv(out.with_name(out.stem+"_summary.csv"),index=False); print(summary.to_string(index=False))

if __name__=="__main__": main()
