from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .cord import SuperCordEncoder
from .attention import CRCField, LoRALinear
from .governance import HLCTC

class CausalLinearCorrection(nn.Module):
    """ACCE-style causal low-rank correction over one auxiliary view."""
    def __init__(self,d_model:int,rank:int=8):
        super().__init__()
        self.align=nn.Linear(d_model,d_model,bias=False)
        self.norm=nn.LayerNorm(d_model)
        self.q=nn.Linear(d_model,rank,bias=False)
        self.k=nn.Linear(d_model,rank,bias=False)
        self.v=nn.Linear(d_model,rank,bias=False)
        self.out=nn.Linear(rank,d_model,bias=False)
        self.gate=nn.Linear(d_model+rank,1)
        self.uncertainty=nn.Linear(d_model+rank,1)
        self.rank=rank

    def forward(self,aux:torch.Tensor,base_view:torch.Tensor,route_scale:torch.Tensor):
        innovation=self.norm(aux-self.align(base_view))
        q=F.elu(self.q(innovation))+1.0
        k=F.elu(self.k(innovation))+1.0
        v=self.v(innovation)
        # Prefix state S_t=sum_{i<=t} k_i outer v_i; z_t=sum_{i<=t} k_i.
        kv=torch.einsum("btr,btd->btrd",k,v)
        state=torch.cumsum(kv,dim=1)
        z=torch.cumsum(k,dim=1)
        numerator=torch.einsum("btr,btrd->btd",q,state)
        denominator=torch.einsum("btr,btr->bt",q,z).unsqueeze(-1).clamp_min(1e-6)
        context=numerator/denominator
        gate_input=torch.cat((innovation,context),dim=-1)
        gate=torch.sigmoid(self.gate(gate_input))*route_scale
        uncertainty=torch.sigmoid(self.uncertainty(gate_input))
        correction=self.out(context)*gate
        # Each branch is bounded relative to the base context.
        return correction,gate,uncertainty,innovation

class ACCEViewAttention(nn.Module):
    """ARCH_ULTIME adaptation of ACCE-C to its four available input views.

    One causal dense base attention is applied to the selected view; the other
    three views supply bounded rank-r causal correction fields. This is an
    experimental four-view mapping of the five-view ARCH 1.0 ACCE design:
    ARCH_ULTIME has no independent META view, so no META correction is claimed.
    """
    def __init__(self,d_model:int,base_index:int=2,n_heads:int=4,rank:int=8,
                 route_low_threshold:float=0.0854114145,route_high_threshold:float=0.6118408442,
                 correction_budget:float=0.50,lora_rank:int=2):
        super().__init__()
        if d_model % n_heads: raise ValueError("d_model must be divisible by n_heads")
        if base_index not in (1,2): raise ValueError("base view must be ST(1) or EMB(2)")
        self.d_model=d_model;self.base_index=base_index;self.n_heads=n_heads
        self.head_dim=d_model//n_heads;self.correction_budget=float(correction_budget)
        self.q=LoRALinear(d_model,d_model,lora_rank)
        self.k=LoRALinear(d_model,d_model,lora_rank)
        self.v=LoRALinear(d_model,d_model,lora_rank)
        self.out=LoRALinear(d_model,d_model,lora_rank)
        self.branches=nn.ModuleDict({str(i):CausalLinearCorrection(d_model,rank) for i in range(4) if i!=base_index})
        self.cord_encoder=SuperCordEncoder(d_model)
        self.cord_weights=nn.Parameter(torch.tensor([0.25,0.20,0.30,0.25]))
        self.distance_strength=nn.Parameter(torch.tensor(0.20))
        self.router=HLCTC(low=route_low_threshold,high=route_high_threshold)
        self.crc=CRCField(d_model)
        self.output_norm=nn.LayerNorm(d_model)
        self.last_metrics:dict[str,float]={}

    def _cord_dissimilarity(self,cords):
        p=cords.position;tau=cords.tension;sig=cords.signature;heat=cords.heat
        dp=torch.sqrt(((p.unsqueeze(2)-p.unsqueeze(1))**2).sum(-1)+1e-8)
        dp=dp/(1.0+dp)
        dt=(tau.unsqueeze(2)-tau.unsqueeze(1)).abs().squeeze(-1)
        ds=1.0-(sig.unsqueeze(2)*sig.unsqueeze(1)).sum(-1).clamp(-1,1)
        dh=(heat.unsqueeze(2)-heat.unsqueeze(1)).abs().squeeze(-1)
        w=F.softplus(self.cord_weights);w=w/w.sum().clamp_min(1e-8)
        return w[0]*dp+w[1]*dt+w[2]*ds+w[3]*dh

    def forward(self,x:torch.Tensor,views:torch.Tensor)->torch.Tensor:
        if views.ndim!=4 or views.shape[2]!=4 or views.shape[-1]!=self.d_model:
            raise ValueError("views must have shape [batch,time,4,d_model]")
        b,t,d=x.shape
        base_view=views[:,:,self.base_index,:]
        base=x+base_view
        q=self.q(base).view(b,t,self.n_heads,self.head_dim).transpose(1,2)
        k=self.k(base).view(b,t,self.n_heads,self.head_dim).transpose(1,2)
        v=self.v(base).view(b,t,self.n_heads,self.head_dim).transpose(1,2)
        cords=self.cord_encoder(base)
        scores=torch.matmul(q,k.transpose(-2,-1))/(self.head_dim**0.5)
        scores=scores-F.softplus(self.distance_strength)*self._cord_dissimilarity(cords).unsqueeze(1)
        causal=torch.triu(torch.ones(t,t,device=x.device,dtype=torch.bool),diagonal=1)
        scores=scores.masked_fill(causal.view(1,1,t,t),torch.finfo(scores.dtype).min)
        probs=torch.softmax(scores,dim=-1)
        base_context=torch.matmul(probs,v).transpose(1,2).contiguous().view(b,t,d)

        route=self.router.route(cords.confidence.squeeze(-1))
        # Conservative route scaling: confident route 0 uses all corrections;
        # route 1 halves them; route 2 relies on the exact dense base path only.
        route_scale=torch.where(route==0,1.0,torch.where(route==1,0.5,0.0)).to(x.dtype).unsqueeze(-1)
        corrections=[];gates=[];uncertainties=[]
        for idx in range(4):
            if idx==self.base_index: continue
            delta,gate,uncertainty,_=self.branches[str(idx)](views[:,:,idx,:],base_view,route_scale)
            base_norm=base_context.norm(dim=-1,keepdim=True).clamp_min(1e-6)
            delta_norm=delta.norm(dim=-1,keepdim=True).clamp_min(1e-6)
            delta=delta*torch.clamp(0.25*base_norm/delta_norm,max=1.0)
            corrections.append(delta);gates.append(gate);uncertainties.append(uncertainty)
        total=torch.stack(corrections,dim=2).sum(dim=2)
        total_norm=total.norm(dim=-1,keepdim=True).clamp_min(1e-6)
        base_norm=base_context.norm(dim=-1,keepdim=True).clamp_min(1e-6)
        total=total*torch.clamp(self.correction_budget*base_norm/total_norm,max=1.0)
        combined=base_context+total
        crc_context,crc_active=self.crc(combined,cords.confidence)
        result=self.out(self.output_norm(combined+crc_context))
        self.last_metrics={
            "fallback_fraction":float((route==2).float().mean().detach().cpu()),
            "route_0_fraction":float((route==0).float().mean().detach().cpu()),
            "route_1_fraction":float((route==1).float().mean().detach().cpu()),
            "route_2_fraction":float((route==2).float().mean().detach().cpu()),
            "correction_to_base_norm":float((total.norm()/base_context.norm().clamp_min(1e-6)).detach().cpu()),
            "crc_inactive_fraction":float((~crc_active).float().mean().detach().cpu()),
            "mean_confidence":float(cords.confidence.mean().detach().cpu()),
        }
        return result
