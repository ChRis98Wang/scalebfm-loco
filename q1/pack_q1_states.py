"""Build mmap packs from already validated, source-disjoint 50 Hz Q1 NPZ files."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import mujoco as mj
import numpy as np
from policy import XML

def pack(root_train, root_eval, dest):
    dest=dest.resolve()
    if dest.exists(): raise FileExistsError(dest)
    m=mj.MjModel.from_xml_path(str(XML))
    names=np.array([m.joint(i).name for i in range(1,m.njnt)])
    low,high=m.jnt_range[1:].T
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix='.q1packs-',dir=dest.parent))
    counts={group:{fold:0 for fold in ('train','eval')} for group in ('long','short')}
    totals={group:{fold:0 for fold in ('train','eval')} for group in ('long','short')}
    fingerprints={}
    try:
        (temp/'long').mkdir(); (temp/'short').mkdir()
        with ExitStack() as stack:
            log={group:stack.enter_context((temp/group/'rows.jsonl').open('w'))
                 for group in totals}
            for split,root in [('train',root_train),('eval',root_eval)]:
                if not root.is_dir(): raise ValueError(f'Not a directory: {root}')
                inputs=sorted(root.rglob('*.npz'))
                if not inputs: raise ValueError(f'No NPZ files in {root}')
                ports={(group,key):stack.enter_context((temp/group/f'{split}.{key}.f32').open('wb'))
                       for group in totals for key in ('q','v')}
                for f in inputs:
                    with np.load(f,allow_pickle=False) as z:
                        q=np.ascontiguousarray(z['q'],dtype='<f4');v=np.ascontiguousarray(z['vel'],dtype='<f4')
                        if (q.ndim!=2 or q.shape[1]!=29 or v.shape!=(len(q),28) or len(q)<2
                           or float(z['fps'].item())!=50 or not np.array_equal(names,z['joint_names'])):
                            raise ValueError(f'wrong dimensions/FPS/joint order: {f}')
                    if (not np.isfinite(q).all() or not np.isfinite(v).all()
                        or not np.allclose(np.linalg.norm(q[:,3:7],axis=1),1,rtol=0,atol=1.e-4)
                        or np.any(q[:,7:]<low-1.e-5) or np.any(q[:,7:]>high+1.e-5)):
                        raise ValueError(f'invalid state values: {f}')
                    sha=hashlib.sha256();sha.update(q);sha.update(v);key=sha.digest()
                    old=fingerprints.get(key)
                    if old is not None:
                        if split!=old: raise ValueError(f'duplicate motion across splits: {f}')
                        continue
                    fingerprints[key]=split
                    group='long' if len(q)>=82 else 'short'
                    i=totals[group][split];j=i+len(q)
                    totals[group][split]=j;counts[group][split]+=1
                    q.tofile(ports[group,'q']);v.tofile(ports[group,'v'])
                    name=re.sub(r'[^A-Za-z0-9_./-]+','_',f.relative_to(root).with_suffix('').as_posix())
                    print(json.dumps(dict(name=name,split=split,i=i,j=j)),file=log[group])
                for group in totals:
                    for key in ('q','v'):ports[group,key].close()
            for group in totals:
                (temp/group/'summary.json').write_text(json.dumps(dict(frames=totals[group],clips=counts[group]),indent=2))
        if (not counts['long']['train'] or not counts['short']['train']
            or not any(r['split']=='eval' and r['j']-r['i']>130
                       for r in map(json.loads,(temp/'long'/'rows.jsonl').read_text().splitlines()))):
            raise ValueError('Need long and short train clips and at least one long eval clip above 130 frames')
        temp.rename(dest)
    except BaseException:
        shutil.rmtree(temp,ignore_errors=True);raise
    print(json.dumps(dict(packs=str(dest),frames=totals,clips=counts)))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True);p.add_argument('--eval',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();pack(a.train,a.eval,a.out)
