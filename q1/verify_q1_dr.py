"""Exercise native contact parameters, COM offsets, effort limits and context routing."""
from dataclasses import replace
import mujoco as mj
import numpy as np
import torch
from demo import make_demo
from policy import XML
from q1_domain import Spec,observe
from q1_domain_ctx import ContextBodyModel,ContextSim,CTX_DIM,update_norms_ctx
from sim import LIMIT,state

class Endpoints(ContextSim):
    def draw(self):
        super().draw()
        self.frictions[:]=(.30,1.50)
        self.masses[:]=self.mass0+np.array([-3.,3.])
        self.com[:]=((-.008,.008,-.005),(.008,-.008,.005))
        self.kps[:]=self.kds[:]=1.
        self.armature[:]=1.
        self.strength[0]=.75;self.strength[1]=1.
        self.delay[:]=(0,1)
        self.pulse_on[:]=True; self.pulse_start[:]=4
        self.pulse[:]=0;self.pulse[0,0]=-10.;self.pulse[1,0]=10.

def main():
    torch.set_num_threads(1)
    M=Endpoints(XML,2)
    ref=make_demo(XML)
    q=np.repeat(ref['q'][:1],2,axis=0);v=np.zeros((2,28))
    M.reset(q,v)
    for i,d in enumerate(M.data):
        ground=[c for c in d.contact if M.floor in c.geom]
        assert ground, 'benchmark standing fixture must touch the floor'
        assert all(np.allclose(c.friction[:2],M.frictions[i],atol=1.e-7) for c in ground)
    np.testing.assert_allclose(M.first['com_measured_m'],M.com,atol=1.e-6)
    np.testing.assert_allclose([m.body_mass.sum() for m in M.models],[M.mass0-3,M.mass0+3],atol=1.e-9)
    np.testing.assert_allclose(M.wm_context[0,0,-6:],[-6.,0,0,0,0,0])
    np.testing.assert_allclose(M.wm_context[1,2,-6:],[9.,0,0,0,0,0])
    np.testing.assert_allclose(M.wm_context[:,3,-6:],0.)
    np.testing.assert_allclose(M.wm_context[:,0,:93],M.wm_context[:,31,:93])

    air=q.copy();air[:,2]+=1.
    M.reset(air,v)
    for _ in range(3): M.step(air[:,7:])
    assert M.data[0].qvel[0]<-.005 and M.data[1].qvel[0]>.005
    M.reset(air,v)
    M.step(np.tile(M.hi,(2,1)))
    for i,d in enumerate(M.data):
        cap=LIMIT*M.strength[i]
        tau=np.abs(d.qfrc_applied[6:])
        assert np.all(tau<=cap+1.e-9) and np.isclose(tau,cap).any()
    delay=torch.as_tensor(M.delay,dtype=torch.bool)
    cur=tuple(torch.ones(2,3)*2 for _ in range(6))
    prev=tuple(torch.ones(2,3) for _ in range(6))
    assert all(torch.equal(a,torch.tensor([[2.,2.,2.],[1.,1.,1.]]))
               for a in observe(cur,prev,delay))
    q=torch.tensor(q,dtype=torch.float32);v=torch.zeros(2,28)
    S=state(q,v)
    model=ContextBodyModel(22,0,hidden=(32,),structured=True,dt=.02)
    truth=tuple(x[:,None].repeat(1,2,*([1]*(x.ndim-1))) for x in S)
    a=q[:,None,7:]
    ctx=torch.from_numpy(M.wm_context)
    b=dict(S=truth,a=a,wm_context=ctx)
    update_norms_ctx(model,b)
    total=CTX_DIM
    assert model.in_dim==223 and model.in_norm.count.item()==2
    torch.testing.assert_close(model.in_norm.mean[79:79+total],ctx[:,0].mean(0))
    with torch.no_grad():
        model.step(S,a[:,0],None,ctx[:,0])
    assert model.in_norm.count.item()==2
    print('PASS: native contact friction endpoints, total mass/COM, pulse/wrench, torque clipping, feedback delay, WM context order and frozen imagined norms')

if __name__=='__main__': main()
