"""Paired real MuJoCo benchmark under nominal and weak-hardware dynamics."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import torch
from policy import NAMES,MASKS,HIST,XML,append,offsets,proprio
from q1_domain import DomainSim,Spec,measured,observe
from sim import Sim,state
from train import initialize
from train_packed import Packed
from train_tail_entry import TailActor,cmd

@torch.no_grad()
def run(a):
    C=torch.load(a.checkpoint,map_location='cpu',weights_only=True); it=int(C['iteration'])
    dev=torch.device('cpu')
    fk,_,_,_=initialize(a.seed,dev,wm_kind='body' if C['config']['wm_kind']=='body_dr' else C['config']['wm_kind'])
    actor=TailActor(); actor.load_state_dict(C['actor']); actor.eval()
    lib=Packed(a.data,fk,dev,split='eval')
    rng=np.random.default_rng(a.seed)
    candidates=[(j,k) for j,k in lib.ranges if k-j>a.steps+34]
    idx=rng.choice(len(candidates),a.windows,replace=False)
    starts=np.array([int(rng.integers(candidates[i][0],candidates[i][1]-a.steps-33)) for i in idx])
    modes=np.repeat(np.arange(len(NAMES)),a.windows//len(NAMES))
    rng.shuffle(modes); lookahead=rng.integers(6,34,a.windows)
    out={}
    for label in ['nominal','weak_hardware']:
        rows=[]
        for b0 in range(0,a.windows,8):
            sl=slice(b0,b0+8);start=torch.from_numpy(starts[sl]); end=start+a.steps+33
            mid=torch.from_numpy(modes[sl]);mask=MASKS[mid]
            off=offsets(8,dev,16);off[:,-1]=torch.from_numpy(lookahead[sl])
            if label=='nominal':
                sim=Sim(XML,8)
            else:
                sim=DomainSim(XML,8,seed=a.seed+241*b0,steps=a.steps,
                              spec=replace(Spec(),torque_scale=(.75,.85),pulse_prob=1.))
            q,v=lib.q[start],lib.v[start];sim.reset(q.numpy(),v.numpy())
            S=state(q,v)
            O=S if label=='nominal' else measured(S,torch.from_numpy(sim.sensor[:,0]))
            delay=torch.from_numpy(sim.delay).bool() if label!='nominal' else None
            h=proprio(O,O[4])[:,None].repeat(1,HIST,1)
            allerr=[]; root_low=[]
            for t in range(a.steps):
                action=actor(h,cmd(O,fk(O),lib,start+t,end,mask,off))
                q,v=map(lambda x:torch.as_tensor(x,dtype=torch.float32),sim.step(action.numpy()))
                nextS=state(q,v)
                if delay is None:
                    O=nextS
                else:
                    cap=(t+1-delay.long()).numpy()
                    O=measured(observe(nextS,S,delay),torch.from_numpy(sim.sensor[np.arange(8),cap]))
                S=nextS;h=append(h,O,action)
                ref=lib.P[start+t+1]; actual=fk(S)[0]
                allerr.append((actual-ref).norm(dim=-1))
                root_low.append((actual[:,0,2]<.22)&(ref[:,0,2]-actual[:,0,2]>.16))
            E=torch.stack(allerr,1)
            low=torch.stack(root_low,1)
            for k in range(8):
                V=E[k,:,mask[k]]
                rows.append(dict(window=b0+k,mode=NAMES[mid[k]],
                                 visible_mean_cm=float(V.mean()*100),
                                 two_cm_hits=float((V<=.02).float().mean()),
                                 wrist_mean_cm=float(E[k,:,[10,13]].mean()*100),
                                 ankle_mean_cm=float(E[k,:,[3,6]].mean()*100),
                                 root_collapse=bool(low[k].unfold(0,8,1).all(-1).any())))
        out[label]=dict(windows=len(rows),collapse_windows=sum(r['root_collapse'] for r in rows),rows=rows)
        for key in ('visible_mean_cm','two_cm_hits','wrist_mean_cm','ankle_mean_cm'):
            vals=[x[key] for x in rows]
            out[label][key]={'mean':float(np.mean(vals)),'p90':float(np.percentile(vals,90))}
    report=dict(iteration=it,seed=a.seed,steps=a.steps,profiles=out,
                collapse_definition='pelvis z below .22m and >.16m below reference for 8 consecutive 50Hz steps')
    tmp=a.output.with_name('.'+a.output.name+'.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)); tmp.replace(a.output)
    print(json.dumps({k:{key:val for key,val in v.items() if key!='rows'} for k,v in out.items()}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=96);p.add_argument('--windows',type=int,default=64)
    p.add_argument('--seed',type=int,default=41221)
    a=p.parse_args()
    if a.windows%8 or a.steps<8: p.error('windows multiple of 8 and steps >=8')
    run(a)
