"""Train-only simulator context for the Q1 BodyModel, normalized from real data."""
import numpy as np
import torch
from dynamics import BodyModel
from q1_domain import DomainSim
import train as T

# Static: total mass, floor friction, pelvis-frame COM (mm), 4 joint vectors.
# Dynamic: mean local force/torque across the exact 10 physics substeps.
STATIC_DIM=5+4*22
CTX_DIM=STATIC_DIM+6
FIELDS=(('mass_kg',1),('floor_mu',1),('com_mm',3),('kp_scale',22),('kd_scale',22),
        ('torque_scale',22),('armature_scale',22),('wrench_n_nm',6))

class ContextSim(DomainSim):
    def reset(self,q,v):
        super().reset(q,v)
        vec=np.column_stack((self.masses,self.frictions,self.com*1000.,
                             self.kps,self.kds,self.strength,self.armature))
        assert vec.shape==(self.n,STATIC_DIM)
        tick=10*np.arange(self.tape_length)[None,:]
        start=self.pulse_start[:,None]
        overlap=np.maximum(0,np.minimum(tick+10,start+self.pulse_ticks)-np.maximum(tick,start))
        eff=overlap[...,None]/10.*self.pulse[:,None,:]
        fixed=np.broadcast_to(vec[:,None,:],(self.n,self.tape_length,STATIC_DIM))
        self.wm_context=np.concatenate((fixed,eff),axis=-1).astype(np.float32)
        self.first['wm_context_fields']=FIELDS

class ContextBodyModel(BodyModel):
    def __init__(self,num_j,xi_dim,**kwargs):
        if xi_dim!=0: raise ValueError('Expected only the intrinsic DR context')
        super().__init__(num_j,CTX_DIM,**kwargs)

    def inputs(self,S,a,ap,xi):
        if xi.shape!=a.shape[:-1]+(CTX_DIM,):
            raise ValueError('Exactly one 99D physical context is required per transition')
        # WorldModel/PDWorldModel apply their columnwise in_norm to the concatenated
        # input (state, joint target error, physical context, geometry).
        return super().inputs(S,a,ap,xi)

@torch.no_grad()
def update_norms_ctx(wm,b):
    slices=(slice(None),slice(None,-1))
    S0,S1=T.idx(b["S"],slices),T.idx(b["S"],(slice(None),slice(1,None)))
    a=b["a"];ctx=b["wm_context"][:,:a.shape[1]]
    wm.in_norm.update(wm.inputs(S0,a,None,ctx))
    wm.out_norm.update(wm.targets(S0,S1)-wm.prior(S0,a))
    wm.inc_norm.update(wm.increments(S0,S1))

def wm_loss_ctx(wm,b,batch,one_step_weight=0.):
    a=b['a'];ctx=b['wm_context']
    K=T.K
    i=torch.randint(len(a),(batch,),device=a.device)
    j=torch.randint(a.shape[1]-K+1,(batch,),device=a.device)
    win=j[:,None]+torch.arange(K,device=a.device)
    S=T.idx(b['S'],(i,j))
    seq=[]
    for k in range(K):
        q=j+k
        S=wm.step(S,a[i,q],None,ctx[i,q]);seq.append(S)
    pred=tuple(torch.stack(z,1) for z in zip(*seq))
    target=T.idx(b['S'],(i[:,None],win+1))
    floors=a.new_tensor([.003]*3+[.005]*3+[.02]*3+[.05]*3+[.003]*22+[.05]*22)
    scale=torch.maximum(wm.inc_norm.std(),floors)
    loss=(wm.state_error(pred,target)/scale).square().mean()
    if one_step_weight:
        src=T.idx(b['S'],(i[:,None],win));cmd=a[i[:,None],win]
        forced=wm.step(src,cmd,None,ctx[i[:,None],win])
        loss=loss+one_step_weight*(wm.state_error(forced,target)/scale).square().mean()
    return loss
