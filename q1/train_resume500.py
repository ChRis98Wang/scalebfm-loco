"""Legacy checkpoint warm start with absolute iteration and restored span sweep cursor."""
import json, os
from pathlib import Path
import torch
import train as T
from train_tail_entry import TailLibrary, TailActor, collect, imagine

class ResumeLibrary(TailLibrary):
    def cases(self,n,margin):
        offset = int(os.environ.get('Q1_RESUME_ITER','0'))
        if offset and not hasattr(self,'_resume_primed'):
            # TailLibrary's first call creates the two deterministic permutations
            # before any other CUDA draws in this trainer. Skip already issued rows,
            # independently per stratum. Replay and optimizer moments did not exist
            # in the legacy weights and are not represented as resumed.
            super().cases(n,margin)
            nl=max(1,n-n//4)
            self._position=[min(offset*number,len(self._sweep[p]))
                            for p,number in enumerate((nl,n-nl))]
            self._resume_primed=True
            print('Q1_RESUME_SPAN_CURSOR',offset,*self._position,flush=True)
        return super().cases(n,margin)

def atomic_save(payload,out):
    tmp=out.with_name('.'+out.name+'.tmp')
    try:
        with tmp.open('wb') as h:
            torch.save(payload,h)
        os.replace(tmp,out)
    finally:
        tmp.unlink(missing_ok=True)

if __name__=='__main__':
    source=Path(T.__file__)
    code=source.read_text()
    changes={
      '    for it in range(1, args.iters + 1):':
      '    start_it = int(ck["iteration"]) if ck else 0\n'
      '    if start_it != int(os.environ.get("Q1_RESUME_ITER", "0")):\n'
      '        raise ValueError("Resume cursor and checkpoint iteration differ")\n'
      '    if start_it >= args.iters:\n'
      '        raise ValueError("Absolute target iteration must exceed source")\n'
      '    for it in range(start_it + 1, args.iters + 1):',
      '            torch.save(': '            atomic_save(',
      'if __name__ == "__main__":':
      'Library=ResumeLibrary\nActor=TailActor\nif __name__ == "__main__":',
    }
    for old,new in changes.items():
        if code.count(old)!=1: raise ValueError('unexpected original entry point')
        code=code.replace(old,new)
    exec(compile(code,str(source),'exec'),globals())
