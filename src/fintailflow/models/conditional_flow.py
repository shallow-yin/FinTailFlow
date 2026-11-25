"""Conditional rectified-flow components used by the MarketFlow baseline."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn

class HistoryEncoder(nn.Module):
    """Encode return history with the original MLP, TCN, or long TCN ablation."""
    def __init__(self, mode: str, assets: int = 10, window: int = 60, hidden: int = 128):
        super().__init__(); self.mode,self.assets,self.window=mode,assets,window
        if mode == "mlp": self.net=nn.Sequential(nn.Linear(window*assets,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        elif mode == "tcn": self.net=self._tcn(assets,hidden)
        elif mode == "long_tcn":
            if window < 252: raise ValueError("long_tcn requires window >= 252")
            self.branches=nn.ModuleList([self._tcn(assets,hidden//2) for _ in (20,60,252)]); self.fuse=nn.Sequential(nn.Linear(3*(hidden//2),hidden),nn.SiLU())
        else: raise ValueError(f"unknown history encoder: {mode}")
    @staticmethod
    def _tcn(assets,hidden): return nn.Sequential(nn.Conv1d(assets,64,3,padding=1),nn.SiLU(),nn.Conv1d(64,hidden,3,padding=1),nn.SiLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten())
    def forward(self,history):
        if history.ndim!=3 or history.shape[-1]!=self.assets: raise ValueError(f"history must have shape [B,T,{self.assets}]")
        if self.mode=="mlp": return self.net(history.flatten(1))
        if self.mode=="tcn": return self.net(history.transpose(1,2))
        fs=[b(history[:,-l:].transpose(1,2)) for b,l in zip(self.branches,(20,60,252))]; return self.fuse(torch.cat(fs,1))

class VectorField(nn.Module):
    """Conditional velocity field with a pluggable history encoder."""
    def __init__(self, condition_dim: int=600, output_dim: int=10, encoder: str="mlp", window: int=60, hidden: int=128, assets: int=10):
        super().__init__(); self.encoder_name,self.window,self.output_dim=encoder,window,output_dim; self.encoder=HistoryEncoder(encoder,assets,window,hidden); self.net=nn.Sequential(nn.Linear(output_dim+hidden+1,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,output_dim))
    def forward(self,x,time,condition): return self.net(torch.cat([x,time,self.encoder(condition)],1))

@dataclass
class MarketOutput:
    scenarios: torch.Tensor
    risk_state: torch.Tensor
    condition: torch.Tensor

class MarketFlow(nn.Module):
    """Market scenario generator with no dependency on PolicyFlow."""
    def __init__(self,assets=10,window=60,encoder="mlp",horizon=1):
        super().__init__(); self.assets,self.window,self.horizon,self.encoder_name=assets,window,horizon,encoder; self.vector_field=VectorField(output_dim=assets*horizon,encoder=encoder,window=window,assets=assets)
    def forward(self,x,time,condition): return self.vector_field(x,time,condition)
    def sample(self,condition,scenarios=500,steps=40):
        samples=sample_euler(self,condition,scenarios,steps,self.assets*self.horizon).reshape(scenarios,self.horizon,self.assets); return MarketOutput(samples,torch.cat([samples.mean((0,1)),samples.std((0,1))]),condition.detach())

def sample_euler(model,condition,scenarios=500,steps=40,assets=10):
    x=torch.randn(scenarios,assets,device=condition.device); condition=condition.reshape(1,condition.shape[-2],condition.shape[-1]).repeat(scenarios,1,1)
    with torch.no_grad():
        for step in range(steps):
            time=torch.full((scenarios,1),(step+.5)/steps,device=x.device); x=x+model(x,time,condition)/steps
    return x
