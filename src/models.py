"""Small comparable recurrent and Transformer forecasters."""
import math
import torch
from torch import nn

class PositionalEncoding(nn.Module):
    def __init__(self,d_model,max_len=512):
        super().__init__(); pos=torch.arange(max_len).unsqueeze(1); div=torch.exp(torch.arange(0,d_model,2)*(-math.log(10000.0)/d_model))
        pe=torch.zeros(max_len,d_model); pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div)
        self.register_buffer("pe",pe.unsqueeze(0))
    def forward(self,x): return x+self.pe[:,:x.size(1)]

class ForecastModel(nn.Module):
    def __init__(self,kind="lstm",input_size=1,horizon=1,hidden=64,quantiles=False):
        super().__init__(); self.kind=kind; self.quantiles=quantiles; out=horizon*(3 if quantiles else 1)
        if kind in ("lstm","gru"):
            cell=nn.LSTM if kind=="lstm" else nn.GRU
            self.encoder=cell(input_size,hidden,2,batch_first=True,dropout=.2)
            self.drop=nn.Dropout(.2); self.head=nn.Linear(hidden,out)
        else:
            self.proj=nn.Linear(input_size,64); self.pos=PositionalEncoding(64)
            layer=nn.TransformerEncoderLayer(64,4,128,.1,batch_first=True)
            self.encoder=nn.TransformerEncoder(layer,2); self.drop=nn.Dropout(.1); self.head=nn.Linear(64,out)
            self.attention=None
    def forward(self,x):
        if self.kind in ("lstm","gru"):
            z=self.encoder(x)[0][:,-1]
        else:
            z=self.encoder(self.pos(self.proj(x))); z=z[:,-1]
        y=self.head(self.drop(z))
        return y.reshape(len(x),-1,3) if self.quantiles else y
    def get_attention(self,x):
        """Return per-layer/head self-attention maps for a Transformer window."""
        if self.kind!='transformer': raise ValueError('Attention is available for the Transformer only.')
        z=self.pos(self.proj(x)); weights=[]
        for layer in self.encoder.layers:
            _,attn=layer.self_attn(z,z,z,need_weights=True,average_attn_weights=False)
            weights.append(attn.detach()); z=layer(z)
        return torch.stack(weights)

def count_parameters(model): return sum(p.numel() for p in model.parameters() if p.requires_grad)\n