"""Isolated DR entry point. The nominal baseline and checkpoint are untouched."""
import os
from pathlib import Path
import train as T
from q1_domain import collect_dr, imagine_dr, write_readback
from q1_domain_ctx import ContextBodyModel, ContextSim, FIELDS, update_norms_ctx, wm_loss_ctx
from train_resume500 import ResumeLibrary, atomic_save
from train_tail_entry import TailActor

if __name__=='__main__':
    src=Path(T.__file__)
    code=src.read_text()
    substitutions={
        '    p.add_argument("--mirror"':
        '    p.add_argument("--short-data", type=Path, help="memory-mapped pack with short clips (also Q1_TAIL_PACK)")\n'
        '    p.add_argument("--mirror"',
                '    args = p.parse_args()': '    p.set_defaults(wm_kind="body_dr")\n    args = p.parse_args()', 
        '    train(args)':
        '    if args.short_data is not None: os.environ["Q1_TAIL_PACK"]=str(args.short_data.resolve())\n'
        '    if not os.environ.get("Q1_TAIL_PACK"): p.error("--short-data is required unless Q1_TAIL_PACK is set")\n'
        '    if args.wm_kind != "body_dr": p.error("the conditioned entry requires --wm-kind body_dr")\n'
        '    train(args)',
        '    sim = Sim(XML, args.envs)':'    sim = ContextSim(XML,args.envs,seed=args.seed,steps=args.steps)',
        '    for it in range(1, args.iters + 1):':
        '    start_it = int(ck["iteration"]) if ck else 0\n'
        '    if start_it != int(os.environ.setdefault("Q1_RESUME_ITER",str(start_it))) or start_it >= args.iters:\n'
        '        raise ValueError("absolute iteration or resume cursor mismatch")\n'
        '    for it in range(start_it+1,args.iters+1):',
        '        replay.append(segment)':'        if it==start_it+1: write_readback(sim,args.out)\n        replay.append(segment)',
        '    cfg.update(clips=lib.names, frames=len(lib.q), wm_k=K, horizon=H)':
        '    cfg.update(clips=lib.names, frames=len(lib.q), wm_k=K, horizon=H, dr_profile="q1-context-v2", wm_context_fields=FIELDS)',
        '            torch.save(':'            atomic_save(',
        'if __name__ == "__main__":':
        'MODELS={**MODELS, "body_dr": ContextBodyModel}\nLibrary=ResumeLibrary\nActor=TailActor\ncollect=collect_dr\nimagine=imagine_dr\nupdate_norms=update_norms_ctx\nwm_loss=wm_loss_ctx\nif __name__ == "__main__":'
    }
    for old,new in substitutions.items():
        if code.count(old)!=1: raise ValueError('pinned trainer changed')
        code=code.replace(old,new)
    exec(compile(code,str(src),'exec'),globals())
