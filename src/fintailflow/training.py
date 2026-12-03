"""Train a conditional rectified-flow model for next-day 10-D returns."""
from __future__ import annotations
import argparse, json, copy, random
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, TensorDataset
from .config import DataConfig
from .data import chronological_splits, load_ff10, make_windows, make_horizon_windows
from .models import VectorField


def window_split_stops(
    train_rows: int,
    validation_end: int,
    window: int,
    horizon: int,
) -> tuple[int, int]:
    """Return sample stops whose complete target paths stay inside each split."""
    target_tail = horizon - 1
    train_stop = train_rows - window - target_tail
    validation_stop = validation_end - window - target_tail
    if train_stop <= 0 or validation_stop <= train_stop:
        raise ValueError("not enough rows for leakage-free horizon windows")
    return train_stop, validation_stop


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="data/ff10_daily.csv"); ap.add_argument("--epochs",type=int,default=50); ap.add_argument("--patience",type=int,default=8); ap.add_argument("--batch-size",type=int,default=256); ap.add_argument("--lr",type=float,default=2e-4); ap.add_argument("--seed",type=int,default=20261123); ap.add_argument("--device",choices=["cpu","cuda"],default=None); ap.add_argument("--encoder",choices=["mlp","tcn","long_tcn"],default="mlp"); ap.add_argument("--window",type=int,default=60); ap.add_argument("--horizon",type=int,default=1); ap.add_argument("--train-start-index",type=int,default=0); ap.add_argument("--train-end-index",type=int,default=None); ap.add_argument("--validation-end-index",type=int,default=None); ap.add_argument("--out",default="artifacts/cfm.pt"); args=ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    df = load_ff10(Path(args.data))
    config = DataConfig(window=args.window)
    train, validation, _ = chronological_splits(df, config)
    cols = [c for c in df.columns if c != "date"]
    raw = df[cols].to_numpy(np.float32)
    cut = len(train) if args.train_end_index is None else args.train_end_index
    validation_cut = cut + len(validation) if args.validation_end_index is None else args.validation_end_index
    if cut <= config.window + args.horizon or not cut < validation_cut < len(raw) or not 0 <= args.train_start_index < cut or max(0, args.train_start_index - config.window) >= cut - config.window - (args.horizon - 1):
        ap.error("split indices must leave a nonempty train, validation, and test period")
    if args.train_start_index and args.train_start_index < config.window:
        ap.error("train-start-index needs earlier lookback rows")
    mu = raw[args.train_start_index:cut].mean(0)
    sd = raw[args.train_start_index:cut].std(0) + 1e-6
    if args.horizon == 1:
        X, Y = make_windows((raw - mu) / sd, config.window)
    else:
        X, Y = make_horizon_windows((raw - mu) / sd, config.window, args.horizon)
    Y = Y.reshape(len(Y), -1)
    train_end, val_end = window_split_stops(
        cut,
        validation_cut,
        config.window,
        args.horizon,
    )
    sample_start = max(0, args.train_start_index - config.window)
    # Each sample i predicts dates i+window through i+window+horizon-1.
    # Validation begins exactly at the first validation target date; its
    # historical input window may read earlier training observations.
    val_start = cut - config.window
    ds=TensorDataset(torch.tensor(X[sample_start:train_end]),torch.tensor(Y[sample_start:train_end])); vds=TensorDataset(torch.tensor(X[val_start:val_end]),torch.tensor(Y[val_start:val_end])); dl=DataLoader(ds,args.batch_size,shuffle=True); vdl=DataLoader(vds,args.batch_size)
    output_dim = len(cols) * args.horizon
    dev=args.device or ("cuda" if torch.cuda.is_available() else "cpu"); model=VectorField(config.window * len(cols), output_dim, encoder=args.encoder, window=config.window, assets=len(cols)).to(dev); opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    history=[]; best_loss=float("inf"); best_state=None; stale=0
    for ep in range(1,args.epochs+1):
        total=0.; count=0
        for cond,y in dl:
            cond,y=cond.to(dev),y.to(dev); x0=torch.randn_like(y); t=torch.rand(len(y),1,device=dev); xt=(1-t)*x0+t*y; target=y-x0; pred=model(xt,t,cond); loss=(pred-target).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step(); total+=loss.item()*len(y); count+=len(y)
        model.eval(); vtotal=0.; vcount=0
        with torch.no_grad():
          for cond,y in vdl:
            cond,y=cond.to(dev),y.to(dev); x0=torch.randn_like(y); t=torch.rand(len(y),1,device=dev); pred=model((1-t)*x0+t*y,t,cond); vtotal+=((pred-(y-x0))**2).mean().item()*len(y); vcount+=len(y)
        train_loss=total/count; val_loss=vtotal/max(vcount,1); history.append({"epoch":ep,"train_loss":train_loss,"val_loss":val_loss}); model.train(); print(f"epoch {ep:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")
        if val_loss < best_loss - 1e-7: best_loss=val_loss; best_state=copy.deepcopy(model.state_dict()); stale=0
        else:
            stale += 1
            if stale >= args.patience: print(f"early_stopping epoch={ep} best_val_loss={best_loss:.6f}"); break
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    if best_state is not None: model.load_state_dict(best_state)
    splits = {
        "train_end": cut,
        "train_start": args.train_start_index,
        "val_end": validation_cut,
        "train_samples": train_end - sample_start,
        "validation_samples": val_end - val_start,
        "horizon_boundary_safe": True,
    }
    torch.save(
        {
            "model": model.state_dict(), "mu": torch.from_numpy(mu),
            "sd": torch.from_numpy(sd), "L": config.window, "cols": cols, "encoder": args.encoder, "horizon": args.horizon, **splits,
            "seed": args.seed, "best_val_loss": best_loss,
        },
        output,
    )
    output.with_suffix(".json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(history).to_csv(output.parent / f"{output.stem}_training_history.csv", index=False)
    pd.DataFrame(history).to_csv(output.parent / "training_history.csv", index=False)
    (output.parent / f"{output.stem}_training_config.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")
    (output.parent / "training_config.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")
if __name__=="__main__": main()
