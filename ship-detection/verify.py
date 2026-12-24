"""Quick CPU checks."""
import torch,numpy as np
import cnn_work as w
from cnn_work import EarlyStopper
# Independent architecture accounting over required and extension families.
for blocks in [[[3]],[[5],[5]],[[3],[3],[3]],[[3,3],[3,3]],[[7],[7]],[[3,3,3],[3,3,3]]]:
 for f in (4,8,16):
  for channels in (1,3):
   for head in ('flatten','gap'):
    m=w.build_cnn(blocks,f,channels,head=head)
    assert sum(p.numel() for p in m.parameters())==w.count_cnn_params(blocks,f,channels,head=head)
    if f==4 and channels==3:
     with torch.no_grad(): out=m(torch.zeros(2,channels,80,80))
     assert out.shape==(2,1) and bool(((out>=0)&(out<=1)).all())
assert w.count_cnn_params([[3,3]],4)==6661
assert w.receptive_field([(3,1)]*3)==w.receptive_field([(7,1)])==7
assert w.receptive_field(w.block_specs([[3],[3],[3]]))==22
# Borders fill with standardized zero; interior content never wraps.
x=torch.arange(25,dtype=torch.float32).reshape(1,1,5,5)
shift=w.translate_tensor(x,1,-2)
assert torch.equal(shift[0,0,1:,:3],x[0,0,:4,2:])
assert torch.count_nonzero(shift[0,0,0,:])==0
assert torch.count_nonzero(shift[0,0,:,3:])==0
assert torch.equal(w.translate_tensor(x,0,0),x)
# min_delta applies to the best QUALIFYING improvement, with a patience counter.
s=EarlyStopper(patience=2,min_delta=.001)
assert not s.step(.5,{'weight':1})
assert not s.step(.4995,{'weight':2})
assert s.step(.4992,{'weight':3})
assert s.best_epoch==1 and s.best_state=={'weight':1}
# Seeded minibatches reproduce across runs, and reshuffle across epochs.
g=torch.Generator().manual_seed(0)
a=torch.randperm(100,generator=g);b=torch.randperm(100,generator=g)
assert not torch.equal(a,b)
assert torch.equal(a,torch.randperm(100,generator=torch.Generator().manual_seed(0)))
print('PASS: parameter counts, image/output shapes, receptive fields, nonwrapping translations, early stopping, and epoch shuffling.')
