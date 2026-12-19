"""Deployable Q1 Actor input contract: only onboard feedback and pelvis-frame goals."""
from pathlib import Path
import torch
from fk import FK,TRACK
from policy import HIST,MASKS,NAMES,VISIBLE,XML
from party.rotations import mat_to_6d,mv3
from train_tail_entry import TailActor

def local_fk(fk,q):
    z=q.new_zeros((*q.shape[:-1],3))
    I=torch.eye(3,device=q.device,dtype=q.dtype).expand(*q.shape[:-1],3,3)
    return fk((z,I,z,z,q,q*0))

def local_target(body,G,U,mask,off,slots,rotation_on=None):
    """Input G,U are already pelvis-local. No global root state is accepted."""
    P,M=body
    visible=mask[:,None,:]&slots[:,:,None]
    G=torch.where(visible[...,None],G,0)
    U=torch.where(visible[...,None,None],U,0)
    e=G-P[:,None]
    er=U@M[:,None].mT
    gR,eR=mat_to_6d(U),mat_to_6d(er)
    if rotation_on is not None:
        rot_valid=rotation_on[:,None,None,None]
        gR,eR=torch.where(rot_valid,gR,0),torch.where(rot_valid,eR,0)
    f=torch.cat((G,e,gR,eR),-1)
    f=torch.where(visible[...,None],f,0).flatten(2)
    time=torch.where(slots,off,0).to(G)*.02
    return torch.cat((f,visible.to(f),time[...,None]),-1)

def emulated_teleop(fk,observed,lib,f,end,mask,off,live,rotation_on=None):
    """Training-only external command source, not a robot-side observation."""
    p,R=observed[:2]
    offsets=torch.where(live[:,None],0,off)
    slot=(f[:,None]+offsets)<=end[:,None]
    slot=slot & (~live[:,None] | (torch.arange(off.shape[1],device=off.device)==0))
    G,U=lib.poses(torch.minimum(f[:,None]+offsets,end[:,None]))
    B=R[:,None,None].mT
    local_pos=mv3(B,G-p[:,None,None])
    local_rot=B@U
    return local_target(local_fk(fk,observed[4]),local_pos,local_rot,mask,offsets,slot,rotation_on)

def onboard_proprio(gyro,gravity,q,qd,applied):
    return torch.cat((.2*gyro,gravity,q,.08*qd,applied),dim=-1)

class RobotLocalController:
    """Pure Actor inference. No simulated state, Dynamics or Critic is read."""
    def __init__(self,checkpoint:Path,device='cpu'):
        self.device=torch.device(device)
        self.actor=TailActor().to(device).eval()
        self.actor.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)['actor'])
        # MJCF is used once to build fixed FK and joint limits, not to run a simulator.
        self.fk=FK(XML).float().to(device)
        self.reset()

    def reset(self):
        self.hist=None

    @staticmethod
    def names(mode):
        return tuple(TRACK[i] for i in VISIBLE[NAMES.index(mode)])

    @torch.no_grad()
    def step(self,gyro_body,gravity_body,joint_q,joint_qd,mode,positions,rotations=None,applied=None,far=16):
        """One 50 Hz step. 1 or 6 keypoint frames in pelvis links, x front/y left/z up."""
        def read(v,shape):
            t=torch.as_tensor(v,device=self.device,dtype=torch.float32)
            if tuple(t.shape)!=tuple(shape) or not torch.isfinite(t).all():
                raise ValueError(f'expected finite {tuple(shape)}')
            return t

        q=read(joint_q,(22,));qd=read(joint_qd,(22,))
        g=read(gravity_body,(3,)); gyro=read(gyro_body,(3,))
        if not .95<=float(g.norm())<=1.05: raise ValueError('expected body-frame unit gravity')
        g=g/g.norm()
        if applied is None and self.hist is not None:
            raise ValueError('provide the 22 final targets sent on the previous tick')
        prev=q if applied is None else read(applied,(22,))
        mid=NAMES.index(mode); ids=list(VISIBLE[mid]);k=len(ids)
        P=torch.as_tensor(positions,device=self.device,dtype=q.dtype)
        if not P.ndim or len(P) not in (1,6): raise ValueError('need one live or six preview frames')
        t=len(P);P=read(P,(t,k,3))
        has_rot=rotations is not None
        R=read(rotations,(t,k,3,3)) if has_rot else q.new_zeros(t,k,3,3)
        if has_rot and (not torch.allclose(R.mT@R,torch.eye(3,device=self.device),atol=1e-3,rtol=0)
                        or (torch.linalg.det(R)<=0).any()):
            raise ValueError('target orientation must be SO(3)')
        if t==6 and (type(far) is not int or not 6<=far<=33):
            raise ValueError('six-frame far offset must be 6–33')
        positions=q.new_zeros(1,6,14,3);rotations=q.new_zeros(1,6,14,3,3)
        positions[0,:t,ids]=P;rotations[0,:t,ids]=R
        off=torch.tensor([[1,2,3,4,5,far] if t==6 else [0]*6],device=self.device)
        slots=(torch.arange(6,device=self.device)<t)[None]
        x=local_target(local_fk(self.fk,q[None]),positions,rotations,MASKS[mid:mid+1].to(q.device),off,slots,torch.tensor([has_rot],device=q.device))
        obs=onboard_proprio(gyro,g,q,qd,prev)[None,None]
        self.hist=obs.repeat(1,HIST,1) if self.hist is None else torch.cat((self.hist[:,1:],obs),1)
        a=self.actor(self.hist,x)
        if not a.isfinite().all(): raise FloatingPointError('invalid actor output')
        return a[0].cpu().numpy().copy()
