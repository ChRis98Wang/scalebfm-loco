"""Independent reset domains for the Q1 500 Hz plant / 50 Hz Actor."""
import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import mujoco as mj
import numpy as np
import torch
import train as T
from sim import KP,KD,LIMIT,Sim,state
from train_tail_entry import TailActor,cmd
from q1_local_actor import emulated_teleop

@dataclass(frozen=True)
class Spec:
    mass_delta_kg: float=3.0
    friction: tuple=(0.30,1.50)
    com_bound_m: tuple=(.008,.008,.005)
    gain: tuple=(.8,1.2)
    delay_frames: tuple=(0,1)
    torque_scale: tuple=(.75,1.0)
    armature_scale: tuple=(.8,1.2)
    # Forget-Me-Not t1-challenges deploy: measured channels only; values in SI.
    # [local gyro(3), local roll/pitch tilt(2), joint angle(22), joint speed(22)]
    gyro_std: float=.025
    tilt_std: float=.006
    q_std: float=.005
    qd_std: float=.10
    gyro_bias: float=.015
    tilt_bias: float=.010
    q_bias: float=.005
    pulse_prob: float=.30
    force_bound_n: tuple=(10.,10.,2.)
    torque_bound_nm: tuple=(1.,1.,.5)
    pulse_duration_s: float=.05

class DomainSim(Sim):
    def __init__(self,xml,n,seed=42,steps=16,spec=Spec(),**_):
        super().__init__(xml,n)
        self.spec=spec
        self.rng=np.random.default_rng(int(seed)^0x51414452)
        self.models=[copy.copy(self.m) for _ in range(n)]
        self.data=[mj.MjData(m) for m in self.models]
        self.base=self.m.body('pelvis').id
        self.floor=self.m.geom('floor').id
        assert self.m.geom_priority[self.floor]>max(self.m.geom_priority[g]
          for g in range(self.m.ngeom) if g!=self.floor)
        self.trunk=np.array([self.base,self.m.body('torso_link').id])
        self.mass0=float(self.m.body_mass.sum())
        self.trunk_mass=float(self.m.body_mass[self.trunk].sum())
        if self.mass0 <= spec.mass_delta_kg:
            raise ValueError('nonpositive target mass')
        ticks=round(spec.pulse_duration_s/self.m.opt.timestep)
        if not np.isclose(ticks*self.m.opt.timestep,spec.pulse_duration_s):
            raise ValueError('pulse not integer number of simulation substeps')
        self.pulse_ticks=ticks
        self.tape_length=steps+T.H+1
        self.rollout_ticks=10*steps
        if spec.pulse_prob and self.rollout_ticks<ticks:
            raise ValueError('pulse does not fit rollout')
        self.resets=0
        self.first=None

    def draw(self):
        s,n=self.spec,self.n
        self.frictions=self.rng.uniform(*s.friction,n)
        self.masses=self.mass0+self.rng.uniform(-s.mass_delta_kg,s.mass_delta_kg,n)
        self.com=self.rng.uniform(-np.array(s.com_bound_m),s.com_bound_m,(n,3))
        self.kps,self.kds=self.rng.uniform(*s.gain,(2,n,22))
        self.delay=self.rng.integers(s.delay_frames[0],s.delay_frames[1]+1,n)
        self.strength=self.rng.uniform(*s.torque_scale,(n,22))
        self.armature=self.rng.uniform(*s.armature_scale,(n,22))
        ns=np.array([s.gyro_std]*3+[s.tilt_std]*2+[s.q_std]*22+[s.qd_std]*22,np.float32)
        bs=np.array([s.gyro_bias]*3+[s.tilt_bias]*2+[s.q_bias]*22+[0.]*22,np.float32)
        sensor_bias=self.rng.uniform(-1,1,(n,49)).astype(np.float32)*bs
        self.sensor=(self.rng.uniform(-3.**.5,3.**.5,(n,self.tape_length,49)).astype(np.float32)
                     *ns+sensor_bias[:,None])
        self.pulse_on=self.rng.random(n)<s.pulse_prob
        self.pulse_start=self.rng.integers(0,max(0,self.rollout_ticks-self.pulse_ticks)+1,n)
        self.pulse=self.rng.uniform(-1,1,(n,6))*np.array((*s.force_bound_n,*s.torque_bound_nm))
        self.pulse[~self.pulse_on]=0.

    def reset(self,q,v):
        if (q.shape!=(self.n,29) or v.shape!=(self.n,28)
            or not np.isfinite(q).all() or not np.isfinite(v).all()
            or not np.allclose(np.linalg.norm(q[:,3:7],axis=1),1.0,atol=1.e-4)):
            raise ValueError('invalid Q1 reset state')
        self.draw();self.tick=0
        com_readback=[]
        for i,(m,d) in enumerate(zip(self.models,self.data)):
            factor=self.masses[i]/self.mass0
            m.body_mass[:]=self.m.body_mass*factor
            m.body_inertia[:]=self.m.body_inertia*factor
            m.dof_armature[6:]=self.m.dof_armature[6:]*self.armature[i]
            m.body_ipos[:]=self.m.body_ipos
            m.geom_friction[self.floor,0]=self.frictions[i]
            mj.mj_resetData(m,d)
            d.qpos[:]=q[i];d.qvel[:]=v[i]
            mj.mj_normalizeQuat(m,d.qpos)
            mj.mj_kinematics(m,d)
            R=d.xmat.reshape(-1,3,3)
            wb=R[self.base]@self.com[i]
            # Shift trunk link CoMs in local axes to achieve the sampled whole-body
            # CoM displacement in the pelvis frame at the reset pose.
            delta=wb*(self.mass0/self.trunk_mass)
            baseline=np.einsum('i,ij->j',self.m.body_mass,
                     d.xpos+np.einsum('ijk,ik->ij',R,self.m.body_ipos))/self.mass0
            m.body_ipos[self.trunk]+=np.einsum('ikj,k->ij',R[self.trunk],delta)
            mj.mj_setConst(m,d)
            mj.mj_resetData(m,d)
            d.qpos[:]=q[i];d.qvel[:]=v[i]
            mj.mj_normalizeQuat(m,d.qpos)
            mj.mj_forward(m,d)
            com_readback.append(R[self.base].T@(d.subtree_com[self.base]-baseline))
        if self.resets==0:
            qx=slice(0,min(8,self.n))
            self.first=dict(spec=asdict(self.spec),nominal_mass_kg=self.mass0,
                            mass_kg=[float(m.body_mass.sum()) for m in self.models][qx],
                            friction=[float(m.geom_friction[self.floor,0]) for m in self.models][qx],
                            com_request_m=self.com[qx].tolist(),
                            com_measured_m=np.asarray(com_readback)[qx].tolist(),
                            kp_scale=self.kps[qx].tolist(),kd_scale=self.kds[qx].tolist(),
                            torque_scale=self.strength[qx].tolist(),armature_scale=self.armature[qx].tolist(),
                            delay_frames=self.delay[qx].tolist(),pulse_start_tick=self.pulse_start[qx].tolist(),
                            body_frame_wrench=self.pulse[qx].tolist())
        self._ready=True; self.resets+=1

    def wrench(self,i,d,tick):
        if self.pulse_on[i] and self.pulse_start[i]<=tick<self.pulse_start[i]+self.pulse_ticks:
            rot=d.xmat[self.base].reshape(3,3)
            return (self.pulse[i].reshape(2,3)@rot.T).ravel()
        return 0.

    def step(self,target):
        if not self._ready: raise RuntimeError('reset before stepping')
        if target.shape!=(self.n,22) or not np.isfinite(target).all():
            raise ValueError('invalid joint targets')
        target=np.clip(target,self.lo,self.hi)
        for i,(m,d,goal) in enumerate(zip(self.models,self.data,target)):
            kp,kd=KP*self.kps[i], KD*self.kds[i]
            effort=LIMIT*self.strength[i]
            for k in range(10):
                d.xfrc_applied[self.base]=self.wrench(i,d,self.tick+k)
                tau=kp*(goal-d.qpos[7:])-kd*d.qvel[6:]
                np.clip(tau,-effort,effort,out=d.qfrc_applied[6:])
                mj.mj_step(m,d)
            d.xfrc_applied[self.base]=0.
            if any(d.warning[k].number for k in (mj.mjtWarning.mjWARN_BADQPOS,
                           mj.mjtWarning.mjWARN_BADQVEL,mj.mjtWarning.mjWARN_BADQACC)):
                raise FloatingPointError(f'invalid Q1 state in DR lane {i}')
        self.tick+=10
        return np.stack([d.qpos for d in self.data]),np.stack([d.qvel for d in self.data])

def observe(current,previous,delay):
    """All Actor state features, including target-frame transforms, use this state."""
    return tuple(torch.where(delay.reshape((len(delay),)+(1,)*(x.ndim-1)),y,x)
                 for x,y in zip(current,previous))

def measured(S,e):
    """Simulated sensor noise, before history packing; no noise in privileged labels."""
    p,R,v,w,q,dq=S
    roll,pitch=e[:,3],e[:,4]
    a,b,c,d=roll.cos(),roll.sin(),pitch.cos(),pitch.sin()
    zero=torch.zeros_like(a)
    A=torch.stack((c,d*b,d*a,zero,a,-b,-d,c*b,c*a),-1).reshape(-1,3,3)
    tilde=R@A
    local=(R.mT@w[...,None]).squeeze(-1)+e[:,:3]
    return p,tilde,v,(tilde@local[...,None]).squeeze(-1),q+e[:,5:27],dq+e[:,27:49]

@torch.no_grad()
def collect_dr(sim,lib,fk,actor,steps,mode,noise):
    n=sim.n;dev=lib.q.device
    start,end=lib.cases(n,steps+T.H+33)
    mask,off=T.sampled_modes(n,dev,mode),T.offsets(n,dev)
    q,v=lib.q[start],lib.v[start]
    sim.reset(q.cpu().numpy(),v.cpu().numpy())
    delay=torch.as_tensor(sim.delay,dtype=torch.bool,device=dev)
    use_local=hasattr(sim,'wm_context')
    live=(torch.rand(n,device=dev)<.25) if use_local else None
    rotation_on=(torch.rand(n,device=dev)<.5) if use_local else None
    sensor=torch.as_tensor(sim.sensor,dtype=q.dtype,device=dev)
    lane=torch.arange(n,device=dev)
    S=state(q,v); O=measured(S,sensor[:,0])
    hist=T.proprio(O,O[4])[:,None].repeat(1,T.HIST,1)
    states,histories,actions=[S],[],[]
    for k in range(steps):
        histories.append(hist)
        f=torch.minimum(start+k,end)
        x=emulated_teleop(fk,O,lib,f,end,mask,off,live,rotation_on) if use_local else cmd(O,fk(O),lib,f,end,mask,off)
        a=actor(hist,x)
        a=(a+noise*torch.randn_like(a)).clamp(actor.lo,actor.hi)
        a=torch.where((f<end)[:,None],a,hist[:,-1,-22:])
        q,v=sim.step(a.cpu().numpy())
        nextS=state(*(torch.as_tensor(x,dtype=torch.float32,device=dev) for x in (q,v)))
        capture=(k+1-delay.long()).clamp_min(0)
        O=measured(observe(nextS,S,delay),sensor[lane,capture]); S=nextS
        hist=T.append(hist,O,a); actions.append(a); states.append(S)
    segment=dict(S=tuple(torch.stack(x,1) for x in zip(*states)),
                hist=torch.stack(histories,1),a=torch.stack(actions,1),
                start=start,end=end,mask=mask,off=off,delay=delay,sensor=sensor)
    if hasattr(sim,'wm_context'):
        segment['wm_context']=torch.as_tensor(sim.wm_context,dtype=torch.float32,device=dev)
        segment['live']=live
        segment['rotation_on']=rotation_on
    return segment

def imagine_dr(wm,actor,critic,fk,lib,b,batch,visible_weight):
    dev=b['a'].device;n,steps=b['a'].shape[:2]
    i=(torch.arange(batch,device=dev)+torch.randint(n,(),device=dev))%n
    start,end=b['start'][i],b['end'][i]
    j=(torch.rand(batch,device=dev)*torch.minimum(end-start,torch.full_like(end,steps))).long()
    S,hist=T.idx(b['S'],(i,j)),b['hist'][i,j]
    delay=b['delay'][i]
    capture=(j-delay.long()).clamp_min(0)
    O=measured(T.idx(b['S'],(i,capture)),b['sensor'][i,capture])
    f=start+j;mask,off=b['mask'][i],b['off'][i]; body=fk(S)
    H=T.H;r=[];d=[];inputs=[];valids=[]
    for k in range(H):
        active=f<end;valids.append(active)
        with torch.no_grad(): inputs.append(T.value_input(S,body,lib,torch.minimum(f,end-1),mask))
        x=emulated_teleop(fk,O,lib,f,end,mask,off,b['live'][i],b['rotation_on'][i]) if 'live' in b else cmd(O,fk(O),lib,f,end,mask,off)
        a=actor(hist,x)
        xi=b['wm_context'][i,j+k] if 'wm_context' in b else a[:,:0]
        predicted=wm.step(S,a,None,xi)
        nextS=tuple(torch.where(active.reshape((len(active),)+(1,)*(x.ndim-1)),y,x)
                    for x,y in zip(S,predicted))
        capture=(j+k+1-delay.long()).clamp_min(0)
        O=measured(observe(nextS,S,delay),b['sensor'][i,capture]);S=nextS
        body=fk(S);f=torch.minimum(f+1,end)
        reward,done=T.reward(body,S,lib,f,a,hist[:,-1,-22:],mask,visible_weight)
        r.append(torch.where(active,reward,0.)); d.append(torch.where(f==end,1.,done))
        hist=T.append(hist,O,a)
    final=T.value_input(S,body,lib,torch.minimum(f,end-1),mask)
    inputs.append(final.detach())
    X,R,D,valid=torch.stack(inputs),torch.stack(r),torch.stack(d),torch.stack(valids)
    boot=critic(final).clamp(-10,10)
    J,_,surv=T.actor_objective(R,D,boot,T.GAMMA)
    with torch.no_grad():
        V=critic(X).clamp(-10,10);ret=V[-1];ys=[]
        for k in reversed(range(H)):
            ret=R[k]+T.GAMMA*(1.-D[k])*((1.-T.LAM)*V[k+1]+T.LAM*ret)
            ys.append(ret)
    return -J.mean()/H,X[:-1][valid],torch.stack(ys[::-1])[valid],surv.detach().mean()

def write_readback(sim,out):
    (Path(out)/'dr_resolved.json').write_text(json.dumps(sim.first,indent=2,allow_nan=False))
