"""Run the rolling five-day plan experiment on a held-out period."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from ..data import load_ff10
from ..models import VectorField, sample_euler
from .rolling import roll_plan

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="data/ff10_daily.csv"); ap.add_argument("--checkpoint",default="artifacts/market_tcn_h5_clean.pt"); ap.add_argument("--max-days",type=int,default=100); ap.add_argument("--scenarios",type=int,default=500); ap.add_argument("--gate",type=float,default=.5); ap.add_argument("--seed",type=int,default=20261123); ap.add_argument("--out",default="artifacts/rolling_replan_clean.csv"); args=ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True); frame=load_ff10(Path(args.data)); cols=ck["cols"]; raw=frame[cols].to_numpy(np.float32); assets=len(cols); horizon=int(ck.get("horizon",5)); window=int(ck["L"]); mean,scale=ck["mu"].numpy(),ck["sd"].numpy(); z=(raw-mean)/scale; model=VectorField(window*assets,assets*horizon,encoder=ck.get("encoder","mlp"),window=window,assets=assets); model.load_state_dict(ck["model"]); model.eval(); start=max(int(ck["val_end"]),250,window); end=min(len(raw)-horizon+1,start+args.max_days) if args.max_days else len(raw)-horizon+1; pending=None; rows=[]
    for i in range(start,end):
        condition=torch.from_numpy(z[i-window:i]); paths=sample_euler(model,condition,args.scenarios,assets=assets*horizon).numpy().reshape(args.scenarios,horizon,assets)*scale+mean; fresh=paths.mean(0)
        if pending is None or len(pending)==0: pending=fresh.copy(); mode="replan"
        else: mode="residual"
        forecast=pending[0].copy(); actual=raw[i]; error=actual-forecast; rows.append({"date":frame.date.iloc[i].date().isoformat(),"index":i,"mode":mode,"forecast_mean":float(forecast.mean()),"actual_mean":float(actual.mean()),"residual_rmse":float(np.sqrt(np.mean(error**2))),"forecast_portfolio_error":float(actual.mean()-forecast.mean())})
        pending=roll_plan(pending if mode=="residual" else fresh,actual,args.gate)
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True); result=pd.DataFrame(rows); result.to_csv(out,index=False); print(result.groupby("mode").agg(days=("index","count"),residual_rmse=("residual_rmse","mean"),portfolio_error_mae=("forecast_portfolio_error",lambda x: np.mean(np.abs(x)))).to_string())

if __name__=="__main__": main()
