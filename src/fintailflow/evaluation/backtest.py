"""Daily probabilistic forecast comparison for the FF10 baseline study."""
from __future__ import annotations
import argparse, random
from pathlib import Path
import numpy as np, pandas as pd, torch
from ..data import load_ff10
from ..models import VectorField, sample_euler
from .metrics import energy_score

def mean_crps(samples, observation):
    first=np.mean(np.abs(samples-observation[None,:]),axis=0); sorted_x=np.sort(samples,axis=0); n=len(sorted_x); weights=(2*np.arange(1,n+1)-n-1); pair=np.sum(weights[:,None]*sorted_x,axis=0)/(n*n); return float(np.mean(first-pair))

def variogram_score(samples, observation, power=.5):
    obs=np.abs(observation[:,None]-observation[None,:])**power; pred=np.mean(np.abs(samples[:,:,None]-samples[:,None,:])**power,axis=0); tri=np.triu_indices(len(observation),1); return float(np.sum((obs[tri]-pred[tri])**2))

def quantile_loss(actual, quantile, alpha=.05): return float((alpha-(actual < quantile))*(actual-quantile))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="data/ff10_daily.csv"); ap.add_argument("--checkpoint",default="artifacts/cfm.pt"); ap.add_argument("--scenarios",type=int,default=500); ap.add_argument("--max-days",type=int,default=100); ap.add_argument("--seed",type=int,default=20261123); ap.add_argument("--output-prefix",default="", help="prefix for per-model output files"); args=ap.parse_args()
    if args.scenarios < 2: ap.error("--scenarios must be at least 2")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True); frame=load_ff10(Path(args.data)); raw=frame[ck["cols"]].to_numpy(np.float32); window=int(ck["L"]); horizon=int(ck.get("horizon",1)); start=max(int(ck["val_end"]),250,window); end=len(raw)-horizon+1 if args.max_days==0 else min(len(raw)-horizon+1,start+args.max_days); mean,scale=ck["mu"].numpy(),ck["sd"].numpy(); standardized=(raw-mean)/scale; model=VectorField(window*raw.shape[1],raw.shape[1]*horizon,encoder=ck.get("encoder","mlp"),window=window,assets=raw.shape[1]); model.load_state_dict(ck["model"]); model.eval(); rng=np.random.default_rng(args.seed); rows=[]
    for i in range(start,end):
        history=raw[i-250:i]; hist_mean=history.mean(0); cov=np.cov(history,rowvar=False)+np.eye(raw.shape[1])*1e-8; lam=.94; ew_cov=np.zeros_like(cov)
        for r in history: ew_cov=lam*ew_cov+(1-lam)*np.outer(r-hist_mean,r-hist_mean)
        ew_cov += np.eye(raw.shape[1])*1e-8; condition=torch.from_numpy(standardized[i-window:i]); flow=sample_euler(model,condition,args.scenarios,assets=raw.shape[1]*horizon).numpy().reshape(args.scenarios,horizon,raw.shape[1])*scale+mean; actual=raw[i:i+horizon]; methods={"Conditional Flow":flow,"Historical Simulation":history[rng.integers(0,len(history),args.scenarios)].reshape(args.scenarios,1,raw.shape[1]).repeat(horizon,axis=1),"Rolling Gaussian":rng.multivariate_normal(hist_mean,cov,args.scenarios*horizon).reshape(args.scenarios,horizon,raw.shape[1]),"EWMA Gaussian":rng.multivariate_normal(hist_mean,ew_cov,args.scenarios*horizon).reshape(args.scenarios,horizon,raw.shape[1])}; ew_actual=float(actual.mean())
        for name,samples in methods.items():
            flat_samples=samples.reshape(args.scenarios,-1); flat_actual=actual.reshape(-1); portfolio=samples.mean((1,2)); q=float(np.quantile(portfolio,.05)); rows.append({"date":frame.date.iloc[i].date().isoformat(),"index":i,"horizon":horizon,"method":name,"energy_score":energy_score(flat_samples,flat_actual),"mean_crps":mean_crps(flat_samples,flat_actual),"variogram_score":variogram_score(flat_samples,flat_actual),"var_95":q,"actual_equal_weight":ew_actual,"var_violation":float(ew_actual<q),"var_quantile_loss":quantile_loss(ew_actual,q)})
    out=Path("artifacts"); out.mkdir(exist_ok=True); prefix=args.output_prefix; daily=pd.DataFrame(rows); daily.to_csv(out/f"{prefix}metrics_by_date.csv",index=False); summary=daily.groupby("method",as_index=False).agg(energy_score=("energy_score","mean"),mean_crps=("mean_crps","mean"),variogram_score=("variogram_score","mean"),var_violation_rate=("var_violation","mean"),var_quantile_loss=("var_quantile_loss","mean"),days=("index","count")); summary.to_csv(out/f"{prefix}baseline_comparison.csv",index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        flow=daily[daily.method=="Conditional Flow"]; fig,ax=plt.subplots(figsize=(10,4)); ax.plot(pd.to_datetime(flow.date),flow.energy_score); ax.set_title("Energy Score by Date"); fig.tight_layout(); fig.savefig(out/f"{prefix}energy_score_by_date.png",dpi=150); plt.close(fig); fig,ax=plt.subplots(figsize=(10,4)); ax.plot(pd.to_datetime(flow.date),flow.var_violation.cumsum()); ax.set_title("VaR 95% Violations"); fig.tight_layout(); fig.savefig(out/f"{prefix}var_violations.png",dpi=150); plt.close(fig)
    except ImportError: print("matplotlib unavailable; CSV outputs were still written")
    print(summary.to_string(index=False))

if __name__=="__main__": main()
