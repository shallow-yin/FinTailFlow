"""Paired rolling residual comparison for MarketFlow and statistical baselines."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from ..data import load_ff10
from ..models import VectorField, sample_euler
from .rolling import residual_correct

def block_sample(history, scenarios, horizon, rng):
    starts=rng.integers(0, len(history)-horizon+1, size=scenarios)
    return np.stack([history[s:s+horizon] for s in starts])

def path_metrics(plan, target):
    err=plan-target[None]
    return float(np.sqrt(np.mean(err**2))), float(np.mean(np.abs(err.mean(2))))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="data/ff10_daily.csv"); ap.add_argument("--checkpoint",default="artifacts/market_tcn_h5_clean.pt"); ap.add_argument("--max-days",type=int,default=100); ap.add_argument("--scenarios",type=int,default=500); ap.add_argument("--gate",type=float,default=.5); ap.add_argument("--seed",type=int,default=20261123); ap.add_argument("--out",default="artifacts/rolling_baseline_comparison_clean.csv"); args=ap.parse_args()
    torch.manual_seed(args.seed); rng=np.random.default_rng(args.seed); ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True); frame=load_ff10(Path(args.data)); raw=frame[ck["cols"]].to_numpy(np.float32); assets=raw.shape[1]; H=int(ck.get("horizon",5)); L=int(ck["L"]); mean,scale=ck["mu"].numpy(),ck["sd"].numpy(); z=(raw-mean)/scale; model=VectorField(L*assets,assets*H,encoder=ck.get("encoder","mlp"),window=L,assets=assets); model.load_state_dict(ck["model"]); model.eval(); start=max(int(ck["val_end"]),250,L); end=min(len(raw)-H+1,start+args.max_days) if args.max_days else len(raw)-H+1; rows=[]
    for i in range(start,end):
        history=raw[i-250:i]; hm=history.mean(0); cov=np.cov(history,rowvar=False)+np.eye(assets)*1e-8; lam=.94; ec=np.zeros_like(cov)
        for r in history: ec=lam*ec+(1-lam)*np.outer(r-hm,r-hm)
        ec += np.eye(assets)*1e-8; flow=sample_euler(model,torch.from_numpy(z[i-L:i]),args.scenarios,assets=assets*H).numpy().reshape(args.scenarios,H,assets)*scale+mean
        methods={"Market Flow":flow,"Historical Simulation":block_sample(history,args.scenarios,H,rng),"Rolling Gaussian":rng.multivariate_normal(hm,cov,args.scenarios*H).reshape(args.scenarios,H,assets),"EWMA Gaussian":rng.multivariate_normal(hm,ec,args.scenarios*H).reshape(args.scenarios,H,assets)}; target=raw[i:i+H]
        for name,scenarios in methods.items():
            raw_plan=scenarios.mean(0); corrected=np.vstack([raw_plan[0],residual_correct(raw_plan,target[0],args.gate)])
            for label,plan in (("raw",raw_plan),("residual",corrected)):
                rmse,portfolio_mae=path_metrics(plan[1:],target[1:]); rows.append({"date":frame.date.iloc[i].date().isoformat(),"index":i,"method":name,"plan_type":label,"horizon":H,"rmse_days_2_to_H":rmse,"portfolio_mae_days_2_to_H":portfolio_mae,"gate":args.gate})
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True); result=pd.DataFrame(rows); result.to_csv(out,index=False); summary=result.groupby(["method","plan_type"],as_index=False).agg(days=("index","count"),rmse_days_2_to_H=("rmse_days_2_to_H","mean"),portfolio_mae_days_2_to_H=("portfolio_mae_days_2_to_H","mean")); summary.to_csv(out.with_name(out.stem+"_summary.csv"),index=False); print(summary.to_string(index=False))

if __name__=="__main__": main()
