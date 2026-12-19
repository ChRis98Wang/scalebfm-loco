"""Boundary-safe fixed-maximum BPTT over the regular and short certified clips."""
import os
from pathlib import Path
import numpy as np
import torch
import train as T
import policy
from train_packed import Packed, Ref

class CombinedRows:
 def __init__(self,a,b):
    self.a,self.b,self.device=a,b,a.device
    self.data_a,self.data_b=a.data,b.data
 def __len__(self): return len(self.a)+len(self.b)
 def __getitem__(self,ix):
    col=slice(None)
    if isinstance(ix,tuple):ix,col=ix
    x=np.asarray(ix.detach().cpu().numpy() if torch.is_tensor(ix) else ix)
    y=np.empty(x.shape+(self.data_a.shape[-1],),dtype=np.float32)
    mask=x<len(self.a)
    y[mask]=self.data_a[x[mask]]
    y[~mask]=self.data_b[x[~mask]-len(self.a)]
    return torch.from_numpy(np.array(y[...,col],copy=True)).to(self.device)

class TailLibrary(Packed):
 def __init__(self, folder,fk,device,pattern='*.npz'):
    super().__init__(folder,fk,device,pattern)
    other=Packed(os.environ['Q1_TAIL_PACK'],fk,device,pattern)
    n0=len(self.q);self.q=CombinedRows(self.q,other.q);self.v=CombinedRows(self.v,other.v)
    self.nlong=len(self.ranges)
    self.names+=other.names;self.ranges += [(a+n0,b+n0) for a,b in other.ranges]
    self._left=torch.tensor([a for a,b in self.ranges],device=device)
    self._right=torch.tensor([b-1 for a,b in self.ranges],device=device)
 def cases(self,n,margin):
    dev=self.q.device
    lengths=self._right-self._left+1
    # Sweep every admitted span once before switching to duration-weighted starts.
    # Draw without replacement on each stratum without rebuilding O(N) arrays each iteration.
    long_count=max(1,n-n//4)
    if not hasattr(self,'_sweep'):
        self._sweep=[torch.randperm(self.nlong,device=dev),
                     torch.randperm(len(self.ranges)-self.nlong,device=dev)+self.nlong]
        self._position=[0,0]
        self._masses=[]
        for part,weights in enumerate(((lengths[:self.nlong]-1).clamp_min(0),
                                       (lengths[self.nlong:]-1).clamp_min(0))):
            assert torch.all(weights>0)
            self._masses.append((weights.cumsum(0),int(weights.sum())))
        print("Q1_SPAN_SWEEP",self.nlong,len(self.ranges)-self.nlong,flush=True)
    draws=[]; bounds=[]
    for part,count in enumerate((long_count,n-long_count)):
        start_missing=self._position[part]; remaining=len(self._sweep[part])-start_missing
        take=min(count,remaining)
        sel=self._sweep[part][start_missing:start_missing+take]
        self._position[part]+=take
        if take<count:
            acc,total=self._masses[part]
            sel=torch.cat((sel,torch.searchsorted(acc,torch.randint(total,(count-take,),device=dev),right=True)+(self.nlong if part else 0)))
        if count:
            begin=self._left[sel];end=self._right[sel]
            # Preserve a full 32-step horizon on most long cases; expose real tails
            # in a fraction of long cases instead of reserving them only as lookahead.
            last=end-1
            if part==0:
                use_tail=torch.rand(count,device=dev)<.10
                full_end=torch.maximum(begin,end-margin)
                last=torch.where(use_tail,last,full_end)
            starts=begin+(torch.rand(count,device=dev)*(last-begin+1)).long()
            draws.append(starts); bounds.append(end)
    start=torch.cat(draws);ends=torch.cat(bounds)
    sh=torch.randperm(n,device=dev);return start[sh],ends[sh]

class TailActor(policy.Actor):
 def forward(self,hist,cmd):
    o,a=hist.split((50,22),-1)
    h=torch.stack((self.act(a),self.obs(o)),2).flatten(1,2)
    h=torch.cat((h,self.query.expand(len(h),1,-1)),1)+self.time
    z=self.hist(h)[:,-1:]
    valid=cmd[...,252:266].ne(0).any(-1)
    unused=~valid.any(-1)
    # Already-ended simulator rows are held at last action; all-zero query is safe.
    valid=valid.clone();valid[:,0]|=unused
    g=self.goal(cmd)
    z=z+self.cross(z,g,g,key_padding_mask=~valid,need_weights=False)[0]
    target=o[:,-1,6:28]+.55*torch.tanh(self.head(z[:,0]))
    return torch.clamp(target,min=self.lo,max=self.hi)

def cmd(S,body,lib,f,end,mask,off):
    ids=f[:,None]+off
    packed=T.command(S,body,lib.poses(torch.minimum(ids,end[:,None])),mask,off)
    return packed.masked_fill((ids>end[:,None])[...,None],0.)

@torch.no_grad()
def collect(sim,lib,fk,actor,steps,mode,noise):
    n=sim.n;dev=lib.q.device
    start,end=lib.cases(n,steps+T.H+33)
    mask,off=T.sampled_modes(n,dev,mode),T.offsets(n,dev)
    q,v=lib.q[start],lib.v[start];sim.reset(q.cpu().numpy(),v.cpu().numpy())
    S=T.state(q,v);hist=T.proprio(S,S[4])[:,None].repeat(1,T.HIST,1)
    states,histories,actions=[S],[],[]
    for k in range(steps):
        histories.append(hist); f=torch.minimum(start+k,end)
        a=actor(hist,cmd(S,fk(S),lib,f,end,mask,off))
        a=(a+noise*torch.randn_like(a)).clamp(actor.lo,actor.hi)
        # WM can observe real post-reference holding dynamics, but Actor and Critic
        # do not get a tracking objective after the last certified reference state.
        a=torch.where((f<end)[:,None],a,hist[:,-1,-22:])
        q,v=sim.step(a.cpu().numpy());S=T.state(*(torch.as_tensor(x,dtype=torch.float32,device=dev) for x in (q,v)))
        hist=T.append(hist,S,a);actions.append(a);states.append(S)
    return dict(S=tuple(torch.stack(x,1) for x in zip(*states)),hist=torch.stack(histories,1),
                a=torch.stack(actions,1),start=start,end=end,mask=mask,off=off)

def imagine(wm,actor,critic,fk,lib,b,batch,visible_weight):
    dev=b['a'].device;n,steps=b['a'].shape[:2]
    i=(torch.arange(batch,device=dev)+torch.randint(n,(),device=dev))%n
    start,end=b['start'][i],b['end'][i]
    j=(torch.rand(batch,device=dev)*torch.minimum(end-start,torch.full_like(end,steps))).long()
    S,hist=T.idx(b['S'],(i,j)),b['hist'][i,j]
    f=start+j;mask,off=b['mask'][i],b['off'][i];body=fk(S)
    H=T.H; r=[];d=[];inputs=[];valids=[]
    for k in range(H):
        active=f<end;valids.append(active)
        with torch.no_grad():inputs.append(T.value_input(S,body,lib,torch.minimum(f,end-1),mask))
        a=actor(hist,cmd(S,body,lib,f,end,mask,off))
        predicted=wm.step(S,a,None,a[:,:0])
        S=tuple(torch.where(active.reshape((len(active),)+(1,)*(x.ndim-1)),y,x) for x,y in zip(S,predicted))
        body=fk(S);f=torch.minimum(f+1,end)
        reward,done=T.reward(body,S,lib,f,a,hist[:,-1,-22:],mask,visible_weight)
        r.append(torch.where(active,reward,0.));d.append(torch.where(f==end,1.,done))
        hist=T.append(hist,S,a)
    final=T.value_input(S,body,lib,torch.minimum(f,end-1),mask)
    inputs.append(final.detach())
    X,R,D,valid=torch.stack(inputs),torch.stack(r),torch.stack(d),torch.stack(valids)
    boot=critic(final).clamp(-10,10)
    J,_,surv=T.actor_objective(R,D,boot,T.GAMMA)
    with torch.no_grad():
        V=critic(X).clamp(-10,10);ret=V[-1];ys=[]
        for k in reversed(range(H)):
            ret=R[k]+T.GAMMA*(1-D[k])*((1-T.LAM)*V[k+1]+T.LAM*ret)
            ys.append(ret)
    # The terminal reference yields its last real tracking transition only;
    # invalid repeated frames have neither actor reward nor critic supervision.
    return -J.mean()/H, X[:-1][valid],torch.stack(ys[::-1])[valid],surv.detach().mean()

if __name__=='__main__':
    source=Path(T.__file__)
    code=source.read_text()
    cutoff='if __name__ == "__main__":'
    assert code.count(cutoff)==1
    injection='from train_tail_entry import TailLibrary, TailActor, collect, imagine\nLibrary=TailLibrary\nActor=TailActor\n'
    exec(compile(code.replace(cutoff,injection+'\n'+cutoff),str(source),'exec'),globals())
