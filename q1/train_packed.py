import json, gc, runpy, sys
from pathlib import Path
import numpy as np
import torch
import policy
from sim import state

class Rows:
    def __init__(self, path, width, device):
        self.data=np.memmap(path,dtype='<f4',mode='r').reshape(-1,width)
        self.device=device
    def __len__(self):return len(self.data)
    def __getitem__(self,k):
        if isinstance(k,tuple):k=tuple(x.detach().cpu().numpy() if torch.is_tensor(x) else x for x in k)
        elif torch.is_tensor(k):k=k.detach().cpu().numpy()
        return torch.from_numpy(np.array(self.data[k],copy=True)).to(self.device)

class Ref:
    def __init__(self,library,i):self.library=library;self.i=i
    def __getitem__(self,k):return self.library.poses(k)[self.i]

class Packed:
    def __init__(self, folder, fk, device, pattern='*.npz', split='train'):
        self.fk=fk; self.q=Rows(Path(folder)/f'{split}.q.f32',29,device)
        self.v=Rows(Path(folder)/f'{split}.v.f32',28,device)
        self.names=[];self.ranges=[]
        for line in (Path(folder)/'rows.jsonl').open():
            r=json.loads(line)
            if r['split']==split and 'i' in r:
                self.ranges.append((r['i'],r['j']));self.names.append(r['name'])
        assert self.ranges and self.ranges[-1][1]==len(self.q)==len(self.v)
        self.P,self.M=Ref(self,0),Ref(self,1)
        self._draws={};self._last=None
        # Staging states only: whole-corpus FK is not stored in GPU memory.
    @torch.no_grad()
    def poses(self,k):
        if self._last is not None and k is self._last[0]:return self._last[1]
        # FK uses pose only. No velocities needed for the reference branch.
        p=self.q[k]; v=p.new_zeros(p.shape[:-1]+(28,))
        out=self.fk(state(p,v)); self._last=(k,out)
        return out
    def goals(self,f,offsets):return self.poses(f[:,None]+offsets)
    def starts(self,n,margin):
        if margin not in self._draws:
            spans=[(i,j-i-margin) for i,j in self.ranges if j-i>margin]
            if not spans:raise ValueError('No valid source windows')
            t=torch.tensor(spans,device=self.q.device)
            self._draws[margin]=(t[:,0],t[:,1].cumsum(0),sum(x[1] for x in spans))
        left,ends,total=self._draws[margin]
        z=torch.randint(total,(n,),device=self.q.device)
        idx=torch.searchsorted(ends,z,right=True)
        return left[idx]+z-torch.where(idx>0,ends[(idx-1).clamp_min(0)],0)

if __name__=='__main__':
    from train import ROOT
    policy.Library=Packed
    runpy.run_path(str(ROOT/'train.py'),run_name='__main__')
